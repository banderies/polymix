//! Lists the texts the interface is written with, for `app_highlight` in tabs that can show
//! patient identifiers: there an agent may only name Polymix's own controls, so a label counts
//! only if it stands in the source as it is. Names, dates and files from the user's data never
//! do (nor does a single letter count, such as a patient's sex). Taken from the source so that it needs no keeping up; a text missed is only not found.

use std::collections::BTreeSet;
use std::path::Path;

const SOURCES: [&str; 5] = ["src", "../polymix-volume/src", "../polymix-segmentation/src", "../polymix-imaging/src", "../polymix-workspace/src"];

fn main() {
    let mut labels = BTreeSet::new();
    for dir in SOURCES {
        println!("cargo::rerun-if-changed={dir}");
        read(Path::new(dir), &mut labels);
    }
    let out = Path::new(&std::env::var("OUT_DIR").expect("set by cargo")).join("ui_labels.txt");
    std::fs::write(out, labels.into_iter().collect::<Vec<_>>().join("\n")).expect("OUT_DIR can be written");
}

fn read(dir: &Path, labels: &mut BTreeSet<String>) {
    for e in std::fs::read_dir(dir).expect("a source folder").flatten() {
        let p = e.path();
        if p.is_dir() {
            read(&p, labels);
        } else if p.extension().is_some_and(|x| x == "rs") && !p.ends_with("pipeline_tests.rs") {
            let text = std::fs::read_to_string(&p).expect("a source file");
            // Tests make up patients: not the interface's.
            literals(before_tests(&text), labels);
        }
    }
}

/// `text` up to its first test module (`mod`, `pub(crate) mod`, …).
fn before_tests(text: &str) -> &str {
    const TEST: &str = "#[cfg(test)]\n";
    let first = text.match_indices(TEST).find(|(k, _)| {
        let line = text[k + TEST.len()..].lines().next().unwrap_or_default();
        line.starts_with("mod ") || (line.starts_with("pub") && line.contains(" mod "))
    });
    first.map_or(text, |(k, _)| &text[..k])
}

/// The plain string literals of `code` that could be a control's label.
fn literals(code: &str, labels: &mut BTreeSet<String>) {
    let c: Vec<char> = code.chars().collect();
    let mut i = 0;
    while i < c.len() {
        match c[i] {
            '/' if c.get(i + 1) == Some(&'/') => {
                while i < c.len() && c[i] != '\n' {
                    i += 1;
                }
            }
            // A character ('"', '\''), not a lifetime.
            '\'' if c.get(i + 1) == Some(&'\\') => {
                i += 3;
                while i < c.len() && c[i] != '\'' {
                    i += 1;
                }
            }
            '\'' if c.get(i + 2) == Some(&'\'') => i += 2,
            // Raw strings (shaders, SQL, …) are skipped whole.
            'r' if matches!(c.get(i + 1), Some('"' | '#')) && (i == 0 || !(c[i - 1].is_alphanumeric() || c[i - 1] == '_')) => {
                let hashes = c[i + 1..].iter().take_while(|x| **x == '#').count();
                if c.get(i + 1 + hashes) == Some(&'"') {
                    i += hashes + 2;
                    while i < c.len() && !(c[i] == '"' && c[i + 1..].iter().take_while(|x| **x == '#').count() >= hashes) {
                        i += 1;
                    }
                    i += hashes;
                }
            }
            '"' => {
                let (mut s, mut plain) = (String::new(), true);
                i += 1;
                while i < c.len() && c[i] != '"' {
                    if c[i] == '\\' {
                        plain = false;
                        i += 1;
                    } else {
                        s.push(c[i]);
                    }
                    i += 1;
                }
                let digits = s.split(|x: char| !x.is_ascii_digit()).any(|run| run.len() >= 4);
                if plain && !digits && s.chars().any(char::is_alphabetic) && (2..=80).contains(&s.trim().chars().count()) && !s.contains(['{', '\n']) {
                    labels.insert(s.trim().to_string());
                }
            }
            _ => {}
        }
        i += 1;
    }
}
