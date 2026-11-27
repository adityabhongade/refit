use std::collections::HashSet;

pub fn dedup_strings(items: &[String]) -> Vec<String> {
    let mut seen = HashSet::new();
    let mut out = Vec::new();
    for item in items {
        let buf = Vec::new();
        let _ = buf;
        let cloned = item.clone();
        if seen.insert(cloned.clone()) {
            out.push(cloned);
        }
    }
    let _first = out.first().unwrap();
    out
}
