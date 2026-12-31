//! Pure, zero-IO vocabulary normalization helpers for post-STT domain terminology cleanup.

use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "camelCase")]
pub struct VocabCorrection {
    pub spoken_hint: String,
    pub correct_term: String,
}

/// Apply word-boundary-aware replacements for recurring ASR misspellings of technical terms.
pub fn apply_local_corrections(text: &str, corrections: &[VocabCorrection]) -> String {
    let mut current = text.trim().to_string();
    if current.is_empty() || corrections.is_empty() {
        return current;
    }

    let mut ordered: Vec<&VocabCorrection> = corrections
        .iter()
        .filter(|c| !c.spoken_hint.trim().is_empty() && !c.correct_term.trim().is_empty())
        .collect();
    ordered.sort_by_key(|a| std::cmp::Reverse(a.spoken_hint.trim().len()));

    for pair in ordered {
        current = replace_case_insensitive_word_boundary(
            &current,
            pair.spoken_hint.trim(),
            pair.correct_term.trim(),
        );
    }
    current
}

fn is_word_char(ch: char) -> bool {
    ch.is_alphanumeric() || ch == '_' || ch == '-'
}

fn replace_case_insensitive_word_boundary(
    haystack: &str,
    needle: &str,
    replacement: &str,
) -> String {
    let h_lower = haystack.to_lowercase();
    let n_lower = needle.to_lowercase();
    if n_lower.is_empty() || !h_lower.contains(&n_lower) {
        return haystack.to_string();
    }

    let mut out = String::with_capacity(haystack.len());
    let mut search_from = 0usize;
    while let Some(rel_idx) = h_lower[search_from..].find(&n_lower) {
        let match_start_lower = search_from + rel_idx;
        let match_end_lower = match_start_lower + n_lower.len();

        if !haystack.is_char_boundary(match_start_lower)
            || !haystack.is_char_boundary(match_end_lower)
        {
            out.push_str(&haystack[search_from..]);
            return out;
        }

        let before_ok = haystack[..match_start_lower]
            .chars()
            .next_back()
            .map(|c| !is_word_char(c))
            .unwrap_or(true);
        let after_ok = haystack[match_end_lower..]
            .chars()
            .next()
            .map(|c| !is_word_char(c))
            .unwrap_or(true);

        if before_ok && after_ok {
            out.push_str(&haystack[search_from..match_start_lower]);
            out.push_str(replacement);
            search_from = match_end_lower;
        } else {
            let next_char_len = haystack[match_start_lower..]
                .chars()
                .next()
                .map(|c| c.len_utf8())
                .unwrap_or(1);
            out.push_str(&haystack[search_from..match_start_lower + next_char_len]);
            search_from = match_start_lower + next_char_len;
        }
    }
    out.push_str(&haystack[search_from..]);
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn replaces_whole_terms_without_corrupting_substrings() {
        let rules = vec![
            VocabCorrection {
                spoken_hint: "was a pea".to_string(),
                correct_term: "WASAPI".to_string(),
            },
            VocabCorrection {
                spoken_hint: "post gres".to_string(),
                correct_term: "PostgreSQL".to_string(),
            },
        ];
        let out = apply_local_corrections(
            "We capture Was A Pea loopback and query Post Gres indexes.",
            &rules,
        );
        assert_eq!(
            out,
            "We capture WASAPI loopback and query PostgreSQL indexes."
        );
    }
}
