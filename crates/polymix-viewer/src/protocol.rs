//! Hanging protocols: which images go into which windows.
//!
//! A [`Protocol`] is a grid of windows and a [`Rule`] for each: which study (the newest, the one
//! before …), which kind of series, in which plane. An arrangement made by hand can be kept as
//! one, and then finds the same series in another patient's studies: by modality and by the
//! words of the series' description, as a technologist would.

use mm_volume::slice::Plane;
use polymix_imaging::image_ref::{header, ImageRef, StudyRef};
use serde_json::{json, Value};

/// Which image a window is to show.
#[derive(Clone, Debug, PartialEq)]
pub struct Rule {
    /// 0: the newest study, 1: the one before it, …
    pub study: usize,
    pub modality: String,
    pub description: String,
    /// The plane it was made in.
    pub made: Plane,
    /// The plane shown (`None`: the one it was made in).
    pub shown: Option<Plane>,
    /// Laid over it.
    pub over: Option<Box<Rule>>,
}

#[derive(Clone, Debug, PartialEq)]
pub struct Protocol {
    pub name: String,
    pub rows: usize,
    pub columns: usize,
    pub windows: Vec<Option<Rule>>,
}

/// An image to hang in a window.
#[derive(Clone, Debug)]
pub struct Hung {
    pub image: ImageRef,
    pub plane: Option<Plane>,
    pub over: Option<ImageRef>,
}

/// The most windows side by side and above each other.
pub const MOST: usize = 4;

/// Descriptions that share less than this of their words are of different series.
const ALIKE: f64 = 0.34;

fn words(s: &str) -> Vec<String> {
    let mut w: Vec<String> = s.to_lowercase().split(|c: char| !c.is_alphanumeric()).filter(|w| !w.is_empty()).map(str::to_string).collect();
    w.sort();
    w.dedup();
    w
}

fn made(i: &ImageRef) -> Plane {
    i.volume.geometry.as_ref().map_or(Plane::Axial, crate::link::native_plane)
}

fn description(i: &ImageRef) -> &str {
    let d = header(&i.volume, "Series", "Description");
    if d.is_empty() { &i.volume.name } else { d }
}

impl Rule {
    /// A rule that finds `i` again.
    pub fn of(i: &ImageRef, study: usize, shown: Option<Plane>) -> Self {
        Self { study, modality: header(&i.volume, "Series", "Modality").into(), description: description(i).into(), made: made(i), shown, over: None }
    }

    /// How well `i` answers it (0: not at all).
    fn fits(&self, i: &ImageRef) -> f64 {
        if header(&i.volume, "Series", "Modality") != self.modality {
            return 0.0;
        }
        let (a, b) = (words(&self.description), words(description(i)));
        let common = a.iter().filter(|w| b.contains(w)).count() as f64;
        let alike = common / (a.len() + b.len()).max(1) as f64 * 2.0;
        if alike < ALIKE {
            return 0.0;
        }
        alike + if made(i) == self.made { 0.25 } else { 0.0 }
    }

    /// The image of `studies` (newest first) it asks for.
    pub fn find<'a>(&self, studies: &'a [StudyRef]) -> Option<&'a ImageRef> {
        let images = &studies.get(self.study)?.images;
        // (The first of the best: a series comes before what was made from it.)
        images.iter().map(|i| (self.fits(i), i)).filter(|(f, _)| *f > 0.0).fold(None, |best: Option<(f64, &ImageRef)>, x| if best.is_some_and(|b| b.0 >= x.0) { best } else { Some(x) }).map(|b| b.1)
    }

    fn to_json(&self) -> Value {
        let mut v = json!({"study": self.study, "modality": self.modality, "description": self.description, "made": self.made.label()});
        if let Some(p) = self.shown {
            v["shown"] = json!(p.label());
        }
        if let Some(o) = &self.over {
            v["over"] = o.to_json();
        }
        v
    }

    fn from_json(v: &Value) -> Option<Self> {
        let plane = |k: &str| v[k].as_str().and_then(|s| Plane::ALL.into_iter().find(|p| p.label() == s));
        Some(Self {
            study: v["study"].as_u64()? as usize,
            modality: v["modality"].as_str()?.into(),
            description: v["description"].as_str()?.into(),
            made: plane("made")?,
            shown: plane("shown"),
            over: v.get("over").and_then(Rule::from_json).map(Box::new),
        })
    }
}

impl Protocol {
    /// What goes where, of `studies` (newest first).
    pub fn hang(&self, studies: &[StudyRef]) -> Vec<Option<Hung>> {
        self.windows
            .iter()
            .map(|r| {
                let r = r.as_ref()?;
                Some(Hung { image: r.find(studies)?.clone(), plane: r.shown, over: r.over.as_ref().and_then(|o| o.find(studies)).cloned() })
            })
            .collect()
    }

    pub fn to_json(&self) -> Value {
        json!({"name": self.name, "rows": self.rows, "columns": self.columns, "windows": self.windows.iter().map(|w| w.as_ref().map(Rule::to_json)).collect::<Vec<_>>()})
    }

    pub fn from_json(v: &Value) -> Option<Self> {
        let n = |k: &str| v[k].as_u64().map(|n| n as usize).filter(|n| (1..=MOST).contains(n));
        let (rows, columns) = (n("rows")?, n("columns")?);
        let mut windows: Vec<Option<Rule>> = v["windows"].as_array()?.iter().map(Rule::from_json).collect();
        windows.resize(rows * columns, None);
        Some(Self { name: v["name"].as_str()?.into(), rows, columns, windows })
    }
}

/// The grid (rows, columns) with the fewest windows that holds `n`, wider than high.
pub fn grid_for(n: usize) -> (usize, usize) {
    match n {
        0 | 1 => (1, 1),
        2 => (1, 2),
        3 => (1, 3),
        4 => (2, 2),
        5 | 6 => (2, 3),
        7 | 8 => (2, 4),
        9 => (3, 3),
        10..=12 => (3, 4),
        _ => (MOST, MOST),
    }
}

/// The series of one study, in order.
pub fn series_in_order(study: &StudyRef) -> (usize, usize, Vec<Option<Hung>>) {
    let (rows, columns) = grid_for(study.images.len());
    let windows = study.images.iter().take(rows * columns).map(|i| Some(Hung { image: i.clone(), plane: None, over: None })).collect();
    (rows, columns, windows)
}

/// The newest study in the left column and the one before it in the right, each row a series
/// both have; of three or four such series (no more are hung), the newest study in the row
/// above and the one before it below: a screen is wide.
pub fn current_and_prior(studies: &[StudyRef]) -> Option<(usize, usize, Vec<Option<Hung>>)> {
    let [now, before, ..] = studies else { return None };
    let hung = |i: &ImageRef| Some(Hung { image: i.clone(), plane: None, over: None });
    let mut pairs: Vec<(&ImageRef, &ImageRef)> = Vec::new();
    for i in &now.images {
        let rule = Rule::of(i, 0, None);
        if let Some(b) = rule.find(std::slice::from_ref(before)).filter(|b| pairs.iter().all(|p| p.1.key() != b.key())) {
            pairs.push((i, b));
        }
    }
    pairs.truncate(4);
    if pairs.is_empty() {
        // Nothing in common: the first of each.
        pairs.push((now.images.first()?, before.images.first()?));
    }
    if pairs.len() > 2 {
        return Some((2, pairs.len(), pairs.iter().map(|p| hung(p.0)).chain(pairs.iter().map(|p| hung(p.1))).collect()));
    }
    Some((pairs.len(), 2, pairs.into_iter().flat_map(|(a, b)| [hung(a), hung(b)]).collect()))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tests::image;

    fn study(date: &str, series: &[(&str, &str)]) -> StudyRef {
        StudyRef { date: date.into(), images: series.iter().map(|(m, d)| image(&format!("{date} {d}"), m, d)).collect(), ..Default::default() }
    }

    fn names(h: &[Option<Hung>]) -> Vec<String> {
        h.iter().map(|h| h.as_ref().map_or("-".into(), |h| h.image.volume.name.clone())).collect()
    }

    #[test]
    fn a_kept_arrangement_finds_the_same_series_in_other_studies() {
        let a = [study("2024", &[("MR", "T2 AX"), ("MR", "T1 AX POST"), ("CT", "HEAD 5.0")]), study("2023", &[("MR", "AX T1 POST GAD"), ("MR", "T2_AX_FS")])];
        let p = Protocol {
            name: "Mine".into(),
            rows: 2,
            columns: 2,
            windows: vec![
                Some(Rule { over: Some(Box::new(Rule::of(&a[0].images[2], 0, None))), ..Rule::of(&a[0].images[1], 0, None) }),
                Some(Rule::of(&a[0].images[1], 1, Some(Plane::Coronal))),
                Some(Rule::of(&a[0].images[0], 1, None)),
                None,
            ],
        };
        let h = p.hang(&a);
        assert_eq!(names(&h), ["2024 T1 AX POST", "2023 AX T1 POST GAD", "2023 T2_AX_FS", "-"]);
        assert_eq!(h[0].as_ref().unwrap().over.as_ref().unwrap().volume.name, "2024 HEAD 5.0");
        assert_eq!(h[1].as_ref().unwrap().plane, Some(Plane::Coronal));
        assert_eq!(Protocol::from_json(&p.to_json()), Some(p.clone()));
        // Nothing like it, or no such study: the window stays empty rather than showing another.
        assert_eq!(names(&p.hang(&[study("2025", &[("MR", "DWI"), ("CT", "T1 AX POST")])])), ["-"; 4]);
    }

    #[test]
    fn current_and_prior_are_paired_by_series() {
        let s = [study("2024", &[("MR", "FLAIR AX"), ("MR", "SWI"), ("MR", "T2 AX")]), study("2023", &[("MR", "T2 AX"), ("MR", "FLAIR AX")])];
        let (rows, columns, h) = current_and_prior(&s).unwrap();
        assert_eq!((rows, columns, names(&h)), (2, 2, vec!["2024 FLAIR AX".into(), "2023 FLAIR AX".into(), "2024 T2 AX".into(), "2023 T2 AX".to_string()]));
        assert!(current_and_prior(&s[..1]).is_none());
        let three = [("MR", "FLAIR AX"), ("MR", "SWI"), ("MR", "T2 AX")];
        let (rows, columns, h) = current_and_prior(&[study("2024", &three), study("2023", &three)]).unwrap();
        assert_eq!((rows, columns, names(&h)[1].as_str(), names(&h)[4].as_str()), (2, 3, "2024 SWI", "2023 SWI"));
        for n in 1..=16 {
            let (r, c) = grid_for(n);
            assert!(r * c >= n && r <= MOST && c <= MOST);
        }
    }
}
