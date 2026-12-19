//! Prompt creation and tokenization always happen outside the timed region.
use std::{env, fs, path::Path};

pub(super) enum Workload {
    Uniform(usize),
    Ragged(Box<tokenizers::Tokenizer>),
    Corpus(Vec<Vec<u32>>),
}

impl Workload {
    pub fn load(directory: &Path, vocab: usize) -> Result<Self, String> {
        let workload = env::var("WORKLOAD").unwrap_or_else(|_| "uniform".into());
        if workload == "uniform" {
            if vocab == 0 {
                return Err("empty vocabulary".into());
            }
            return Ok(Self::Uniform(vocab));
        }
        let tok = tokenizers::Tokenizer::from_file(directory.join("tokenizer.json"))
            .map_err(|e| e.to_string())?;
        match workload.as_str() {
            "ragged" => Ok(Self::Ragged(Box::new(tok))),
            "corpus" => {
                let path = env::var("CORPUS").map_err(|_| "corpus requires CORPUS=<file>")?;
                let mut paragraphs = Vec::new();
                for line in fs::read_to_string(path).map_err(|e| e.to_string())?.lines() {
                    let enc = tok.encode(line, false).map_err(|e| e.to_string())?;
                    if enc.get_ids().iter().any(|&t| t as usize >= vocab) {
                        return Err("token outside model vocabulary".into());
                    }
                    if !enc.is_empty() {
                        paragraphs.push(enc.get_ids().to_vec());
                    }
                }
                if paragraphs.is_empty() {
                    return Err("empty corpus".into());
                }
                Ok(Self::Corpus(paragraphs))
            }
            _ => Err("expected uniform, ragged or corpus".into()),
        }
    }

    pub fn name(&self) -> &'static str {
        match self {
            Self::Ragged(_) => "ragged",
            Self::Uniform(_) => "uniform",
            Self::Corpus(_) => "corpus",
        }
    }

    // Use entire paragraphs up to the given budget. Concatenate adjacent
    // ones for the long request and any teacher-forced continuation.
    pub fn samples(
        &self,
        c: usize,
        n: usize,
        out: usize,
    ) -> Result<Vec<(Vec<u32>, Vec<u32>)>, String> {
        let Self::Corpus(paragraphs) = self else {
            return Err("forced labels require WORKLOAD=corpus".into());
        };
        let mut rows = Vec::with_capacity(c);
        for row in 0..c {
            let mut i = (row * 137 + 11) % paragraphs.len();
            let len = if row == 0 {
                n
            } else {
                n.min(paragraphs[i].len())
            };
            let mut x = Vec::with_capacity(len + out);
            while x.len() < len + out {
                let p = &paragraphs[i];
                x.extend_from_slice(&p[..p.len().min(len + out - x.len())]);
                i = (i + 1) % paragraphs.len();
            }
            let labels = x.split_off(len);
            rows.push((x, labels));
        }
        Ok(rows)
    }

    pub fn prompts(&self, c: usize, n: usize) -> Result<Vec<Vec<u32>>, String> {
        if matches!(self, Self::Corpus(_)) {
            return Ok(self.samples(c, n, 0)?.into_iter().map(|(x, _)| x).collect());
        }
        if let Self::Ragged(tok) = self {
            // Raw text continuations. Rotate topics, length, and suffix; leave
            // padding out of the prompt. Tokenization is outside the timed region.
            let topics = [
                (
                    "We use binary search to locate an item in a sorted list. At each step we compare a midpoint and discard half of the remaining candidates.",
                    "Write a Python function to find the lower bound.\n",
                ),
                (
                    "An orchard has five rows of apple trees. In the morning the workers picked twenty apples from each row. Before lunch they packed the apples into bags of ten.",
                    "How many bags did they fill? Explain the calculation.\n",
                ),
                (
                    "Clouds over the bay broke apart as the last ferry crossed. The harbor lights came on one by one, and the fishermen turned toward home.",
                    "Continue this story in two sentences.\n",
                ),
                (
                    "Dans cette petite ville, les magasins ferment à midi le samedi. Le marché reste ouvert tout l'après-midi.",
                    "Translate the passage into English.\n",
                ),
                (
                    "The database stores orders, customers and delivery addresses. An order can have multiple items, but only one customer.",
                    "List the keys and relationships.\n",
                ),
                (
                    "The water cycle moves water between land, the ocean, and the atmosphere. Plants release moisture into the air. Cold air can hold less water vapor.",
                    "Why does rain fall?\n",
                ),
            ];
            let mut input = Vec::new();
            for r in 0..c {
                let (topic, question) = topics[r % topics.len()];
                let budget = if r == 0 {
                    n
                } else {
                    (n / 5 + (r * 157 + 31) % (n - n / 5)).max(1)
                };
                let text = format!(
                    "Document {}. {}\n{}",
                    r + 1,
                    topic.repeat(budget / 12 + 1),
                    question
                );
                let enc = tok.encode(text, false).map_err(|e| e.to_string())?;
                let ids = enc.get_ids();
                input.push(ids[ids.len().saturating_sub(budget)..].to_vec());
            }
            return Ok(input);
        }
        let Self::Uniform(vocab) = *self else {
            unreachable!()
        };
        Ok((0..c)
            .map(|r| {
                (0..n)
                    .map(|i| ((1000 + (i * 17 + r * 131) % 30000) % vocab) as u32)
                    .collect()
            })
            .collect())
    }
}
