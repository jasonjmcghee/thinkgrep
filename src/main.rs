use memmap2::Mmap;
use ort::session::{builder::GraphOptimizationLevel, Session};
use ort::value::Tensor;
use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use simsimd::SpatialSimilarity;
use std::cmp::Ordering;
use std::collections::BinaryHeap;
use std::collections::{HashMap, HashSet, VecDeque};
use std::fs::{self, File, OpenOptions};
use std::io::{self, BufRead, BufReader, Read, Write};
use std::path::{Path, PathBuf};
use std::sync::{Mutex, OnceLock};
use std::time::{SystemTime, UNIX_EPOCH};
use tokenizers::Tokenizer;

const DIM: usize = 384;
const MODEL_ID: &str = "sentence-transformers/all-MiniLM-L6-v2";
const MODEL_DIR_NAME: &str = "all-MiniLM-L6-v2";
const MODEL_ONNX: &str = "onnx/model.onnx";
const MODEL_TOKENIZER: &str = "tokenizer.json";

#[derive(Clone, Debug)]
struct IndexEntry {
    id: String,
    summary: String,
    source_path: Option<String>,
    start: Option<usize>,
    end: Option<usize>,
    stored_path: Option<String>,
}

fn sanitize_tsv_field(value: &str) -> String {
    value
        .replace('\t', " ")
        .replace('\n', " ")
        .replace('\r', " ")
}

fn parse_optional_usize(raw: &str) -> Option<usize> {
    if raw.is_empty() {
        None
    } else {
        raw.parse::<usize>().ok()
    }
}

fn parse_index_line(line: &str) -> Option<IndexEntry> {
    let parts: Vec<&str> = line.split('\t').collect();
    if parts.len() < 3 {
        return None;
    }

    let source_path = parts.get(3).copied().unwrap_or("");
    let source_path = if source_path.is_empty() {
        None
    } else {
        Some(source_path.to_string())
    };

    Some(IndexEntry {
        id: parts[0].to_string(),
        summary: parts[2].to_string(),
        source_path,
        start: parts.get(4).and_then(|v| parse_optional_usize(v)),
        end: parts.get(5).and_then(|v| parse_optional_usize(v)),
        stored_path: parts.get(6).and_then(|v| {
            if v.is_empty() {
                None
            } else {
                Some((*v).to_string())
            }
        }),
    })
}

fn read_index_entries(db: &PathBuf) -> Vec<IndexEntry> {
    let index_path = db.join("index.tsv");
    match File::open(index_path) {
        Ok(file) => BufReader::new(file)
            .lines()
            .filter_map(|l| l.ok())
            .filter_map(|line| parse_index_line(&line))
            .collect(),
        Err(_) => Vec::new(),
    }
}

fn chunk_bounds(content: &str, chunk_chars: usize, overlap_chars: usize) -> Vec<(usize, usize)> {
    if chunk_chars == 0 {
        return vec![(0, content.len())];
    }

    let mut char_offsets: Vec<usize> = content.char_indices().map(|(idx, _)| idx).collect();
    char_offsets.push(content.len());
    let total_chars = char_offsets.len().saturating_sub(1);
    if total_chars == 0 {
        return vec![(0, 0)];
    }

    let mut ranges = Vec::new();
    let mut start_char = 0usize;

    while start_char < total_chars {
        let end_char = (start_char + chunk_chars).min(total_chars);
        ranges.push((char_offsets[start_char], char_offsets[end_char]));
        if end_char >= total_chars {
            break;
        }

        let step_back = overlap_chars.min(chunk_chars.saturating_sub(1));
        let mut next_start = end_char.saturating_sub(step_back);
        if next_start <= start_char {
            next_start = start_char + 1;
        }
        start_char = next_start;
    }

    ranges
}

fn summarize_chunk(text: &str, max_chars: usize) -> String {
    let clean = text.split_whitespace().collect::<Vec<_>>().join(" ");
    clean.chars().take(max_chars).collect()
}

fn compute_scores(vectors: &[f32], query: &[f32], n: usize) -> Vec<f32> {
    let total_values = n * DIM;
    let rows = &vectors[..total_values.min(vectors.len())];

    let score_row = |row: &[f32]| {
        f32::dot(row, query).unwrap_or_else(|| {
            row.iter()
                .zip(query.iter())
                .map(|(a, b)| (*a as f64) * (*b as f64))
                .sum()
        }) as f32
    };

    if n >= 20_000 {
        rows.par_chunks_exact(DIM).map(score_row).collect()
    } else {
        rows.chunks_exact(DIM).map(score_row).collect()
    }
}

#[derive(Serialize, Deserialize)]
struct Config {
    max_items: Option<usize>,
    top_k: usize,
}

impl Default for Config {
    fn default() -> Self {
        Self {
            max_items: None,
            top_k: 50,
        }
    }
}

struct Embedder {
    session: Mutex<Session>,
    tokenizer: Tokenizer,
}

fn pick_existing(base: &Path, candidates: &[&str]) -> Option<PathBuf> {
    candidates
        .iter()
        .map(|rel| base.join(rel))
        .find(|candidate| candidate.exists())
}

fn default_model_dir() -> PathBuf {
    dirs::home_dir()
        .unwrap_or_else(|| PathBuf::from("."))
        .join(".thinkgrep")
        .join("models")
        .join(MODEL_DIR_NAME)
}

fn resolve_model_paths() -> (PathBuf, PathBuf) {
    let base = std::env::var("TG_MODEL_DIR")
        .map(PathBuf::from)
        .unwrap_or_else(|_| default_model_dir());

    let model = pick_existing(&base, &[MODEL_ONNX, "model.onnx"]);
    let tokenizer = pick_existing(&base, &[MODEL_TOKENIZER, "onnx/tokenizer.json"]);

    match (model, tokenizer) {
        (Some(model), Some(tokenizer)) => (model, tokenizer),
        _ => panic!(
            "model files not found in {}.\nRun ./setup.sh once to install {}.",
            base.display(),
            MODEL_ID
        ),
    }
}

fn model() -> &'static Embedder {
    static MODEL: OnceLock<Embedder> = OnceLock::new();
    MODEL.get_or_init(|| {
        let (onnx_path, tokenizer_path) = resolve_model_paths();
        let session = Session::builder()
            .expect("unable to create ONNX session builder")
            .with_optimization_level(GraphOptimizationLevel::Level3)
            .expect("unable to set ONNX optimization level")
            .commit_from_file(onnx_path)
            .expect("unable to open model.onnx");
        let tokenizer = Tokenizer::from_file(tokenizer_path).expect("unable to open tokenizer");
        Embedder {
            session: Mutex::new(session),
            tokenizer,
        }
    })
}

fn embed(text: &str, prompt_prefix: &str) -> Vec<f32> {
    let m = model();
    let use_nomic_prefix = std::env::var("TG_USE_NOMIC_PREFIX")
        .map(|v| v == "1" || v.eq_ignore_ascii_case("true"))
        .unwrap_or(false);
    let input = if use_nomic_prefix {
        format!("{prompt_prefix}: {text}")
    } else {
        text.to_string()
    };
    let enc = m
        .tokenizer
        .encode(input, true)
        .expect("tokenization failed for input text");
    let ids: Vec<i64> = enc.get_ids().iter().map(|&x| x as i64).collect();
    let mask: Vec<i64> = enc.get_attention_mask().iter().map(|&x| x as i64).collect();
    let len = ids.len();

    let mut session = m.session.lock().expect("session lock poisoned");
    let model_inputs: Vec<String> = session
        .inputs()
        .iter()
        .map(|outlet| outlet.name().to_string())
        .collect();

    let mut feed: Vec<(String, Tensor<i64>)> = Vec::with_capacity(model_inputs.len());
    for input_name in model_inputs {
        let tensor = match input_name.as_str() {
            "input_ids" => Tensor::<i64>::from_array(([1usize, len], ids.clone()))
                .expect("invalid input_ids tensor shape"),
            "attention_mask" => Tensor::<i64>::from_array(([1usize, len], mask.clone()))
                .expect("invalid attention_mask tensor shape"),
            "token_type_ids" => Tensor::<i64>::from_array(([1usize, len], vec![0_i64; len]))
                .expect("invalid token_type_ids tensor shape"),
            "position_ids" => {
                let position_ids: Vec<i64> = (0..len).map(|i| i as i64).collect();
                Tensor::<i64>::from_array(([1usize, len], position_ids))
                    .expect("invalid position_ids tensor shape")
            }
            other => panic!("unsupported model input: {other}"),
        };
        feed.push((input_name, tensor));
    }

    let outputs = session.run(feed).expect("model inference failed");
    let raw: Vec<f32> = outputs[0]
        .try_extract_tensor::<f32>()
        .expect("failed to extract embedding tensor")
        .1
        .to_vec();

    let mut emb = vec![0.0_f32; DIM];
    if raw.len() == DIM {
        emb.copy_from_slice(&raw);
    } else if raw.len() >= DIM {
        let seq = raw.len() / DIM;
        let steps = seq.min(mask.len());
        let mut active_tokens = 0usize;
        for token_idx in 0..steps {
            if mask[token_idx] <= 0 {
                continue;
            }
            let base = token_idx * DIM;
            if base + DIM > raw.len() {
                break;
            }
            for d in 0..DIM {
                emb[d] += raw[base + d];
            }
            active_tokens += 1;
        }
        if active_tokens > 0 {
            let inv = 1.0_f32 / active_tokens as f32;
            emb.iter_mut().for_each(|x| *x *= inv);
        } else {
            emb.copy_from_slice(&raw[..DIM]);
        }
    }

    let norm = emb.iter().map(|x| x * x).sum::<f32>().sqrt();
    if norm > 0.0 {
        emb.iter_mut().for_each(|x| *x /= norm);
    }
    emb
}

fn default_db() -> PathBuf {
    dirs::home_dir()
        .unwrap_or_else(|| PathBuf::from("."))
        .join(".memory")
        .join("long-term.vg")
}

fn parse_args() -> (String, Vec<String>, PathBuf, Option<PathBuf>, Option<usize>) {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let mut cmd = String::new();
    let mut rest = Vec::new();
    let mut db = default_db();
    let mut also: Option<PathBuf> = None;
    let mut top_k: Option<usize> = None;

    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--db" => {
                if let Some(v) = args.get(i + 1) {
                    db = PathBuf::from(v);
                    i += 2;
                } else {
                    eprintln!("missing value for --db");
                    std::process::exit(2);
                }
            }
            "--also" => {
                if let Some(v) = args.get(i + 1) {
                    also = Some(PathBuf::from(v));
                    i += 2;
                } else {
                    eprintln!("missing value for --also");
                    std::process::exit(2);
                }
            }
            "--top" => {
                if let Some(v) = args.get(i + 1) {
                    match v.parse::<usize>() {
                        Ok(parsed) => top_k = Some(parsed),
                        Err(_) => {
                            eprintln!("invalid --top value: {v}");
                            std::process::exit(2);
                        }
                    }
                    i += 2;
                } else {
                    eprintln!("missing value for --top");
                    std::process::exit(2);
                }
            }
            _ if cmd.is_empty() => {
                cmd = args[i].clone();
                i += 1;
            }
            _ => {
                rest.push(args[i].clone());
                i += 1;
            }
        }
    }

    (cmd, rest, db, also, top_k)
}

fn load_config(db: &PathBuf) -> Config {
    let path = db.join("config.json");
    if path.exists() {
        match fs::read_to_string(path)
            .ok()
            .and_then(|raw| serde_json::from_str::<Config>(&raw).ok())
        {
            Some(cfg) => cfg,
            None => Config::default(),
        }
    } else {
        Config::default()
    }
}

fn load_lru(db: &PathBuf) -> VecDeque<String> {
    let path = db.join("lru.txt");
    if path.exists() {
        match File::open(path) {
            Ok(file) => BufReader::new(file)
                .lines()
                .filter_map(|l| l.ok())
                .filter(|line| !line.trim().is_empty())
                .collect(),
            Err(_) => VecDeque::new(),
        }
    } else {
        VecDeque::new()
    }
}

fn save_lru(db: &PathBuf, lru: &VecDeque<String>) {
    let mut f = File::create(db.join("lru.txt")).expect("unable to save lru.txt");
    for id in lru {
        writeln!(f, "{id}").expect("unable to write lru entry");
    }
}

fn now_ts() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .expect("system clock is before unix epoch")
        .as_secs()
}

fn usage() {
    eprintln!("thinkgrep (tg) - semantic memory search\n");
    eprintln!("usage: tg <command> [args] [--db <path.vg>] [--also <path.vg>]\n");
    eprintln!("commands:");
    eprintln!("  init [--max <n>] [--top <k>]    create new .vg database");
    eprintln!("  insert <summary> [--content <text> | --file <path> | -] [--chunk <chars>] [--overlap <chars>]");
    eprintln!("  bulk-insert <file|dir>... [--chunk <chars>] [--overlap <chars>]");
    eprintln!("  search <query> [--top <k>]");
    eprintln!("  get <id>");
    eprintln!("  forget <id>                     remove from active set (tombstone)");
    eprintln!("  count");
    eprintln!("  list                            show items in LRU order");
    eprintln!("  prune                           evict to max_items");
    eprintln!("  path                            print db path");
}

fn main() {
    let (cmd, args, db, also, top_k) = parse_args();

    match cmd.as_str() {
        "init" => init(&args, &db),
        "insert" => insert(&args, &db, also.as_ref()),
        "bulk-insert" => bulk_insert(&args, &db, also.as_ref()),
        "search" => search(&args, &db, top_k),
        "get" => get(&args, &db),
        "forget" => forget(&args, &db),
        "count" => count(&db),
        "list" => list(&db),
        "prune" => prune(&db),
        "path" => println!("{}", db.display()),
        _ => usage(),
    }
}

fn init(args: &[String], db: &PathBuf) {
    let mut max_items: Option<usize> = None;
    let mut top_k: usize = 50;

    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--max" => {
                if let Some(v) = args.get(i + 1) {
                    max_items = v.parse().ok();
                }
                i += 2;
            }
            "--top" => {
                if let Some(v) = args.get(i + 1) {
                    if let Ok(parsed) = v.parse::<usize>() {
                        top_k = parsed;
                    }
                }
                i += 2;
            }
            _ => i += 1,
        }
    }

    fs::create_dir_all(db.join("docs")).expect("unable to create docs/ directory");

    let config = Config { max_items, top_k };
    fs::write(
        db.join("config.json"),
        serde_json::to_string_pretty(&config).expect("unable to serialize config"),
    )
    .expect("unable to write config.json");

    if !db.join("lru.txt").exists() {
        File::create(db.join("lru.txt")).expect("unable to create lru.txt");
    }

    eprintln!("initialized: {}", db.display());
}

fn insert(args: &[String], db: &PathBuf, also: Option<&PathBuf>) {
    if args.is_empty() {
        eprintln!(
            "usage: tg insert <summary> [--content <text> | --file <path> | -] [--chunk <chars>] [--overlap <chars>]"
        );
        std::process::exit(2);
    }

    let mut summary = String::new();
    let mut content: Option<String> = None;
    let mut source_path: Option<PathBuf> = None;
    let mut chunk_chars: Option<usize> = None;
    let mut overlap_chars: usize = 0;

    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--content" => {
                if let Some(v) = args.get(i + 1) {
                    content = Some(v.clone());
                    i += 2;
                } else {
                    eprintln!("missing value for --content");
                    std::process::exit(2);
                }
            }
            "--file" => {
                if let Some(path) = args.get(i + 1) {
                    source_path = Some(PathBuf::from(path));
                    let mut s = String::new();
                    File::open(path)
                        .expect("unable to open --file path")
                        .read_to_string(&mut s)
                        .expect("unable to read --file content");
                    content = Some(s);
                    i += 2;
                } else {
                    eprintln!("missing value for --file");
                    std::process::exit(2);
                }
            }
            "--chunk" => {
                if let Some(v) = args.get(i + 1) {
                    match v.parse::<usize>() {
                        Ok(0) => chunk_chars = None,
                        Ok(n) => chunk_chars = Some(n),
                        Err(_) => {
                            eprintln!("invalid --chunk value: {v}");
                            std::process::exit(2);
                        }
                    }
                    i += 2;
                } else {
                    eprintln!("missing value for --chunk");
                    std::process::exit(2);
                }
            }
            "--overlap" => {
                if let Some(v) = args.get(i + 1) {
                    match v.parse::<usize>() {
                        Ok(n) => overlap_chars = n,
                        Err(_) => {
                            eprintln!("invalid --overlap value: {v}");
                            std::process::exit(2);
                        }
                    }
                    i += 2;
                } else {
                    eprintln!("missing value for --overlap");
                    std::process::exit(2);
                }
            }
            "-" => {
                let mut s = String::new();
                io::stdin()
                    .read_to_string(&mut s)
                    .expect("unable to read stdin");
                content = Some(s);
                i += 1;
            }
            other => {
                if !summary.is_empty() {
                    summary.push(' ');
                }
                summary.push_str(other);
                i += 1;
            }
        }
    }

    if summary.trim().is_empty() {
        eprintln!("insert summary cannot be empty");
        std::process::exit(2);
    }

    let content = content.unwrap_or_else(|| summary.clone());
    let _inserted = insert_document(
        db,
        also,
        &summary,
        &content,
        source_path.as_deref(),
        chunk_chars,
        overlap_chars,
    );
}

fn collect_files(path: &Path, out: &mut Vec<PathBuf>) {
    if path.is_file() {
        out.push(path.to_path_buf());
        return;
    }

    if path.is_dir() {
        if path
            .extension()
            .and_then(|ext| ext.to_str())
            .map(|ext| ext.eq_ignore_ascii_case("vg"))
            .unwrap_or(false)
        {
            return;
        }
        if let Ok(entries) = fs::read_dir(path) {
            for entry in entries.filter_map(|e| e.ok()) {
                collect_files(&entry.path(), out);
            }
        }
    }
}

fn bulk_insert(args: &[String], db: &PathBuf, also: Option<&PathBuf>) {
    if args.is_empty() {
        eprintln!("usage: tg bulk-insert <file|dir>... [--chunk <chars>] [--overlap <chars>]");
        std::process::exit(2);
    }

    let mut targets: Vec<PathBuf> = Vec::new();
    let mut chunk_chars: usize = 1000;
    let mut overlap_chars: usize = 150;

    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--chunk" => {
                if let Some(v) = args.get(i + 1) {
                    match v.parse::<usize>() {
                        Ok(n) if n > 0 => chunk_chars = n,
                        _ => {
                            eprintln!("invalid --chunk value: {v}");
                            std::process::exit(2);
                        }
                    }
                    i += 2;
                } else {
                    eprintln!("missing value for --chunk");
                    std::process::exit(2);
                }
            }
            "--overlap" => {
                if let Some(v) = args.get(i + 1) {
                    match v.parse::<usize>() {
                        Ok(n) => overlap_chars = n,
                        Err(_) => {
                            eprintln!("invalid --overlap value: {v}");
                            std::process::exit(2);
                        }
                    }
                    i += 2;
                } else {
                    eprintln!("missing value for --overlap");
                    std::process::exit(2);
                }
            }
            other => {
                targets.push(PathBuf::from(other));
                i += 1;
            }
        }
    }

    if targets.is_empty() {
        eprintln!("bulk-insert requires at least one file or directory path");
        std::process::exit(2);
    }

    let mut files: Vec<PathBuf> = Vec::new();
    for target in targets {
        collect_files(&target, &mut files);
    }
    files.sort();
    files.dedup();

    let mut file_count = 0usize;
    let mut chunk_count = 0usize;
    for file in files {
        let content = match fs::read_to_string(&file) {
            Ok(v) => v,
            Err(_) => {
                eprintln!("skipped non-text or unreadable file: {}", file.display());
                continue;
            }
        };

        let summary = file
            .file_name()
            .and_then(|n| n.to_str())
            .unwrap_or("file")
            .to_string();
        let inserted = insert_document(
            db,
            also,
            &summary,
            &content,
            Some(&file),
            Some(chunk_chars),
            overlap_chars,
        );
        file_count += 1;
        chunk_count += inserted;
    }

    eprintln!("bulk-insert complete: files={file_count} chunks={chunk_count}");
}

fn insert_document(
    db: &PathBuf,
    also: Option<&PathBuf>,
    summary: &str,
    content: &str,
    source_path: Option<&Path>,
    chunk_chars: Option<usize>,
    overlap_chars: usize,
) -> usize {
    if let Some(chunk_size) = chunk_chars {
        if chunk_size > 0 {
            let ranges = chunk_bounds(content, chunk_size, overlap_chars);
            let total = ranges.len();
            let primary_doc_id = next_chunk_doc_id(db);
            let also_doc_id = also.map(next_chunk_doc_id);
            for (idx, (start, end)) in ranges.into_iter().enumerate() {
                let chunk_text = &content[start..end];
                let snippet = summarize_chunk(chunk_text, 72);
                let chunk_summary = format!("{summary} [chunk {}/{}] {}", idx + 1, total, snippet);
                let vec = embed(chunk_text, "search_document");
                let chunk_num = idx + 1;
                let primary_rel = format!("chunks/{:06}_{:04}.txt", primary_doc_id, chunk_num);
                insert_to_db(
                    db,
                    &chunk_summary,
                    chunk_text,
                    &vec,
                    source_path,
                    Some(start),
                    Some(end),
                    Some(&primary_rel),
                );
                if let (Some(also_db), Some(also_doc_id)) = (also, also_doc_id) {
                    let also_rel = format!("chunks/{:06}_{:04}.txt", also_doc_id, chunk_num);
                    insert_to_db(
                        also_db,
                        &chunk_summary,
                        chunk_text,
                        &vec,
                        source_path,
                        Some(start),
                        Some(end),
                        Some(&also_rel),
                    );
                }
            }
            return total;
        }
    }

    let vec = embed(summary, "search_document");
    insert_to_db(db, summary, content, &vec, source_path, None, None, None);
    if let Some(also_db) = also {
        insert_to_db(also_db, summary, content, &vec, source_path, None, None, None);
    }
    1
}

fn next_id(index_path: &PathBuf) -> usize {
    if !index_path.exists() {
        return 0;
    }

    match File::open(index_path) {
        Ok(file) => BufReader::new(file).lines().count(),
        Err(_) => 0,
    }
}

fn next_chunk_doc_id(db: &PathBuf) -> usize {
    let seq_path = db.join("chunk_doc_seq.txt");
    let current = fs::read_to_string(&seq_path)
        .ok()
        .and_then(|raw| raw.trim().parse::<usize>().ok())
        .unwrap_or(0);
    let next = current + 1;
    fs::write(&seq_path, format!("{next}\n")).expect("unable to update chunk_doc_seq.txt");
    next
}

fn insert_to_db(
    db: &PathBuf,
    summary: &str,
    content: &str,
    vec: &[f32],
    source_path: Option<&Path>,
    start: Option<usize>,
    end: Option<usize>,
    stored_rel_path: Option<&str>,
) {
    fs::create_dir_all(db.join("docs")).expect("unable to create docs directory");

    let index_path = db.join("index.tsv");
    let id = next_id(&index_path);
    let id_str = format!("{id:06}");
    let rel_path = stored_rel_path
        .map(|s| s.to_string())
        .unwrap_or_else(|| format!("docs/{id_str}.txt"));
    let abs_payload_path = db.join(&rel_path);
    if let Some(parent) = abs_payload_path.parent() {
        fs::create_dir_all(parent).expect("unable to create payload directory");
    }

    let mut vectors_file = OpenOptions::new()
        .create(true)
        .append(true)
        .open(db.join("vectors.bin"))
        .expect("unable to open vectors.bin");
    vectors_file
        .write_all(bytemuck::cast_slice(vec))
        .expect("unable to append vector");

    let mut index_file = OpenOptions::new()
        .create(true)
        .append(true)
        .open(&index_path)
        .expect("unable to open index.tsv");
    let source_field = source_path
        .map(|p| sanitize_tsv_field(&p.to_string_lossy()))
        .unwrap_or_default();
    let start_field = start.map(|v| v.to_string()).unwrap_or_default();
    let end_field = end.map(|v| v.to_string()).unwrap_or_default();
    writeln!(
        index_file,
        "{id_str}\t{}\t{}\t{}\t{}\t{}\t{}",
        now_ts(),
        sanitize_tsv_field(summary),
        source_field,
        start_field,
        end_field,
        sanitize_tsv_field(&rel_path)
    )
    .expect("unable to append index row");

    fs::write(&abs_payload_path, content).expect("unable to write doc content");

    let mut lru = load_lru(db);
    lru.push_front(id_str.clone());

    let config = load_config(db);
    if let Some(max) = config.max_items {
        while lru.len() > max {
            if let Some(evict_id) = lru.pop_back() {
                evict(db, &evict_id);
            }
        }
    }
    save_lru(db, &lru);

    eprintln!("inserted [{id_str}]: {summary}");
}

fn evict(db: &PathBuf, id: &str) {
    let mut removed = false;
    if let Some(entry) = read_index_entries(db).into_iter().find(|entry| entry.id == id) {
        if let Some(stored) = entry.stored_path {
            let payload_path = if Path::new(&stored).is_absolute() {
                PathBuf::from(stored)
            } else {
                db.join(stored)
            };
            if payload_path.exists() {
                fs::remove_file(payload_path).expect("unable to remove payload during eviction");
                removed = true;
            }
        }
    }

    if !removed {
        let doc_path = db.join("docs").join(format!("{id}.txt"));
        if doc_path.exists() {
            fs::remove_file(doc_path).expect("unable to remove doc during eviction");
        }
    }
    eprintln!("evicted [{id}]");
}

fn search(args: &[String], db: &PathBuf, top_k_override: Option<usize>) {
    if args.is_empty() {
        eprintln!("usage: tg search <query> [--top <k>]");
        std::process::exit(2);
    }

    let config = load_config(db);
    let top_k = top_k_override.unwrap_or(config.top_k);
    let query = embed(&args.join(" "), "search_query");

    let file = match File::open(db.join("vectors.bin")) {
        Ok(f) => f,
        Err(_) => {
            eprintln!("no vectors yet in {}", db.display());
            return;
        }
    };

    let mmap = unsafe { Mmap::map(&file).expect("unable to mmap vectors.bin") };
    let vectors: &[f32] = bytemuck::cast_slice(&mmap);
    let n = vectors.len() / DIM;
    if n == 0 {
        return;
    }

    let lru = load_lru(db);
    let use_active_filter = !lru.is_empty();
    let mut active_bitmap = vec![false; n];
    let mut active_fallback: HashSet<String> = HashSet::new();
    for id in lru {
        match id.parse::<usize>() {
            Ok(parsed) if parsed < n => active_bitmap[parsed] = true,
            _ => {
                active_fallback.insert(id);
            }
        }
    }

    let scores = compute_scores(vectors, &query, n);

    let index = read_index_entries(db);
    if index.is_empty() {
        eprintln!("index.tsv not found in {}", db.display());
        return;
    }

    #[derive(Clone, Copy, PartialEq)]
    struct ScoredIdx {
        score: f32,
        idx: usize,
    }
    impl Eq for ScoredIdx {}
    impl Ord for ScoredIdx {
        fn cmp(&self, other: &Self) -> Ordering {
            self.score
                .partial_cmp(&other.score)
                .unwrap_or(Ordering::Equal)
                .then_with(|| self.idx.cmp(&other.idx))
        }
    }
    impl PartialOrd for ScoredIdx {
        fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
            Some(self.cmp(other))
        }
    }

    let mut top_heap: BinaryHeap<std::cmp::Reverse<ScoredIdx>> = BinaryHeap::new();
    let max_idx = n.min(index.len());

    for i in 0..max_idx {
        let entry = &index[i];
        if use_active_filter {
            let active = match entry.id.parse::<usize>() {
                Ok(parsed) if parsed < active_bitmap.len() => active_bitmap[parsed],
                _ => active_fallback.contains(entry.id.as_str()),
            };
            if !active {
                continue;
            }
        }

        let candidate = ScoredIdx {
            score: scores[i],
            idx: i,
        };

        if top_heap.len() < top_k {
            top_heap.push(std::cmp::Reverse(candidate));
            continue;
        }

        if let Some(current_min) = top_heap.peek() {
            if candidate.score > current_min.0.score {
                let _ = top_heap.pop();
                top_heap.push(std::cmp::Reverse(candidate));
            }
        }
    }

    let mut winners: Vec<ScoredIdx> = top_heap.into_iter().map(|r| r.0).collect();
    winners.sort_by(|a, b| {
        b.score
            .partial_cmp(&a.score)
            .unwrap_or(Ordering::Equal)
            .then_with(|| a.idx.cmp(&b.idx))
    });

    for winner in winners {
        let entry = &index[winner.idx];
        let location = match (&entry.source_path, entry.start, entry.end) {
            (Some(path), Some(start), Some(end)) => format!("  ({}:{}-{})", path, start, end),
            _ => String::new(),
        };
        println!(
            "{:.4}  [{}]  {}{}",
            winner.score, entry.id, entry.summary, location
        );
    }
}

fn normalize_id(id: &str) -> String {
    if id.chars().all(|c| c.is_ascii_digit()) {
        match id.parse::<usize>() {
            Ok(num) => format!("{num:06}"),
            Err(_) => id.to_string(),
        }
    } else {
        id.to_string()
    }
}

fn get(args: &[String], db: &PathBuf) {
    let Some(raw_id) = args.first() else {
        eprintln!("usage: tg get <id>");
        std::process::exit(2);
    };

    let normalized = normalize_id(raw_id);
    let index = read_index_entries(db);
    let entry = index.iter().find(|entry| entry.id == normalized);
    let payload_path = entry.and_then(|entry| entry.stored_path.as_ref()).map(|stored| {
        if Path::new(stored).is_absolute() {
            PathBuf::from(stored)
        } else {
            db.join(stored)
        }
    });

    let default_path = db.join("docs").join(format!("{normalized}.txt"));
    let first_path = payload_path.as_ref().unwrap_or(&default_path);

    match fs::read_to_string(first_path) {
        Ok(content) => print!("{content}"),
        Err(_) => {
            if first_path != &default_path {
                if let Ok(content) = fs::read_to_string(&default_path) {
                    print!("{content}");
                    return;
                }
            }
            if let Some(entry) = entry {
                if let (Some(source), Some(start), Some(end)) =
                    (&entry.source_path, entry.start, entry.end)
                {
                    match fs::read_to_string(source) {
                        Ok(full) => {
                            if start <= end && end <= full.len() {
                                print!("{}", &full[start..end]);
                                return;
                            }
                        }
                        Err(_) => {}
                    }
                }
            }
            eprintln!("not found: {raw_id}");
        }
    }
}

fn forget(args: &[String], db: &PathBuf) {
    let Some(raw_id) = args.first() else {
        eprintln!("usage: tg forget <id>");
        std::process::exit(2);
    };

    let id = normalize_id(raw_id);
    let mut lru = load_lru(db);
    let original_len = lru.len();
    lru.retain(|x| x != &id);

    if lru.len() == original_len {
        eprintln!("not in active set: {id}");
        return;
    }

    save_lru(db, &lru);
    evict(db, &id);
}

fn count(db: &PathBuf) {
    let lru = load_lru(db);
    if !lru.is_empty() {
        println!("{}", lru.len());
        return;
    }

    if let Ok(file) = File::open(db.join("vectors.bin")) {
        println!("{}", file.metadata().expect("metadata unavailable").len() as usize / (DIM * 4));
    } else {
        println!("0");
    }
}

fn list(db: &PathBuf) {
    let lru = load_lru(db);
    let index = read_index_entries(db);
    let lookup: HashMap<String, String> = index
        .iter()
        .map(|entry| (entry.id.clone(), entry.summary.clone()))
        .collect();

    for id in &lru {
        let summary = lookup.get(id).map(|s| s.as_str()).unwrap_or("");
        println!("[{id}]  {summary}");
    }
}

fn prune(db: &PathBuf) {
    let config = load_config(db);
    if let Some(max) = config.max_items {
        let mut lru = load_lru(db);
        while lru.len() > max {
            if let Some(id) = lru.pop_back() {
                evict(db, &id);
            }
        }
        save_lru(db, &lru);
    }
}
