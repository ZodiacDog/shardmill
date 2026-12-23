// SPDX-License-Identifier: MIT
// Copyright (c) 2025-2026 Michael L. McKnight (ML), ML Innovations Research Lab
// Contributor: Korg (AI assistant, Grok Bot)

//! Deterministic multi-source dataset mixing and temperature-scaled sampling.

use std::collections::{BTreeMap, HashSet};

#[derive(Debug, Clone)]
pub struct MixingConfig {
    pub weights: Option<BTreeMap<String, f64>>,
    pub temperature: f64,
    pub total_samples: Option<usize>,
    pub seed: u64,
    pub allow_upsampling: bool,
}

impl Default for MixingConfig {
    fn default() -> Self {
        Self {
            weights: None,
            temperature: 1.0,
            total_samples: None,
            seed: 0x5A4D111,
            allow_upsampling: true,
        }
    }
}

#[derive(Debug, Clone, Default)]
pub struct MixingReport {
    pub total_output: usize,
    pub source_counts: BTreeMap<String, usize>,
    pub effective_weights: BTreeMap<String, f64>,
    pub documents: Vec<String>,
    pub sources: Vec<String>,
}

struct SplitMix64(u64);

impl SplitMix64 {
    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    fn shuffle(&mut self, slice: &mut [usize]) {
        for i in (1..slice.len()).rev() {
            let j = (self.next_u64() as usize) % (i + 1);
            slice.swap(i, j);
        }
    }
}

pub fn compute_temperature_weights(
    sizes: &BTreeMap<String, usize>,
    temperature: f64,
) -> Result<BTreeMap<String, f64>, String> {
    if temperature <= 0.0 {
        return Err("temperature must be > 0".to_string());
    }
    let mut raw = BTreeMap::new();
    let mut total = 0.0f64;
    for (k, &v) in sizes {
        let w = if v > 0 {
            (v as f64).powf(1.0 / temperature)
        } else {
            0.0
        };
        total += w;
        raw.insert(k.clone(), w);
    }
    let mut out = BTreeMap::new();
    for (k, w) in raw {
        out.insert(k, if total > 0.0 { w / total } else { 0.0 });
    }
    Ok(out)
}

pub fn mix_datasets(
    datasets: &BTreeMap<String, Vec<String>>,
    cfg: &MixingConfig,
) -> Result<MixingReport, String> {
    let non_empty: BTreeMap<String, &Vec<String>> = datasets
        .iter()
        .filter(|(_, v)| !v.is_empty())
        .map(|(k, v)| (k.clone(), v))
        .collect();
    let mut report = MixingReport::default();
    if non_empty.is_empty() {
        return Ok(report);
    }

    let eff_weights = if let Some(ref wmap) = cfg.weights {
        let mut raw = BTreeMap::new();
        let mut sum = 0.0;
        for k in non_empty.keys() {
            let w = wmap.get(k).copied().unwrap_or(0.0).max(0.0);
            sum += w;
            raw.insert(k.clone(), w);
        }
        if sum <= 0.0 {
            return Err("Sum of mixing weights for non-empty sources must be > 0".to_string());
        }
        raw.into_iter().map(|(k, w)| (k, w / sum)).collect()
    } else {
        let sizes: BTreeMap<String, usize> =
            non_empty.iter().map(|(k, v)| (k.clone(), v.len())).collect();
        compute_temperature_weights(&sizes, cfg.temperature)?
    };

    for (k, &w) in &eff_weights {
        report
            .effective_weights
            .insert(k.clone(), (w * 1e6).round() / 1e6);
    }

    let target_total = cfg
        .total_samples
        .unwrap_or_else(|| non_empty.values().map(|v| v.len()).sum());
    if target_total == 0 {
        return Ok(report);
    }

    let mut rng = SplitMix64(cfg.seed);
    let names: Vec<String> = non_empty.keys().cloned().collect();
    let mut cursors: BTreeMap<String, usize> = names.iter().map(|k| (k.clone(), 0)).collect();
    let mut orders: BTreeMap<String, Vec<usize>> = BTreeMap::new();
    for k in &names {
        let mut order: Vec<usize> = (0..non_empty[k].len()).collect();
        rng.shuffle(&mut order);
        orders.insert(k.clone(), order);
    }

    let mut deficits: BTreeMap<String, f64> = names.iter().map(|k| (k.clone(), 0.0)).collect();
    let mut exhausted: HashSet<String> = HashSet::new();

    for _ in 0..target_total {
        let active: Vec<&String> = names
            .iter()
            .filter(|k| !exhausted.contains(*k) && eff_weights[*k] > 0.0)
            .collect();
        if active.is_empty() {
            break;
        }
        for k in &active {
            *deficits.get_mut(*k).unwrap() += eff_weights[*k];
        }
        let chosen = active
            .iter()
            .copied()
            .max_by(|a, b| {
                deficits[*a]
                    .partial_cmp(&deficits[*b])
                    .unwrap_or(std::cmp::Ordering::Equal)
                    .then_with(|| a.cmp(b))
            })
            .unwrap()
            .clone();
        *deficits.get_mut(&chosen).unwrap() -= 1.0;

        let docs = non_empty[&chosen];
        let pos = cursors[&chosen];
        let cur_pos = if pos >= docs.len() {
            if !cfg.allow_upsampling {
                exhausted.insert(chosen);
                continue;
            }
            rng.shuffle(orders.get_mut(&chosen).unwrap());
            0
        } else {
            pos
        };
        let doc_idx = orders[&chosen][cur_pos];
        cursors.insert(chosen.clone(), cur_pos + 1);
        if cur_pos + 1 >= docs.len() && !cfg.allow_upsampling {
            exhausted.insert(chosen.clone());
        }
        report.documents.push(docs[doc_idx].clone());
        report.sources.push(chosen.clone());
        *report.source_counts.entry(chosen).or_insert(0) += 1;
        report.total_output += 1;
    }

    Ok(report)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_mix_datasets_weighted() {
        let mut ds = BTreeMap::new();
        ds.insert("code".to_string(), vec!["fn a() {}".into(), "fn b() {}".into()]);
        ds.insert("prose".to_string(), vec!["Hello world.".into(), "Good morning.".into()]);
        let mut weights = BTreeMap::new();
        weights.insert("code".to_string(), 0.75);
        weights.insert("prose".to_string(), 0.25);
        let rep = mix_datasets(
            &ds,
            &MixingConfig {
                weights: Some(weights),
                total_samples: Some(20),
                ..Default::default()
            },
        )
        .unwrap();
        assert_eq!(rep.total_output, 20);
        assert_eq!(rep.source_counts["code"], 15);
        assert_eq!(rep.source_counts["prose"], 5);
    }
}
