use std::ops::Range;
use std::time::Duration;

use super::pb;
use super::ssml::{Decoded, Span};

/// A timeline point the engine reports by index, so its element can be annotated.
pub(super) enum Marker {
    Mark(String),
    Break(Duration),
}

/// What the input side records for the output side: where engine text came from and
/// which element each engine mark stands for.
#[derive(Default)]
pub(super) struct Book {
    /// Spans of decoded text, positioned at their byte offset in the engine input.
    pieces: Vec<(usize, Span)>,
    length: usize,
    pub markers: Vec<(Marker, Range<usize>)>,
}

impl Book {
    pub fn append(&mut self, decoded: &Decoded) {
        self.pieces.extend(decoded.spans.iter().map(|span| (self.length + span.text.start, span.clone())));
        self.length += decoded.text.len();
    }

    /// Engine marks are named by their index here.
    pub fn marker(&mut self, marker: Marker, source: Range<usize>) -> String {
        self.markers.push((marker, source));
        (self.markers.len() - 1).to_string()
    }

    /// SSML byte ranges an engine input range came from; separators map to nothing.
    pub fn ranges(&self, range: Range<usize>) -> Vec<pb::SourceRange> {
        let first = self.pieces.partition_point(|(start, span)| start + span.text.len() <= range.start);
        let mut ranges: Vec<Range<usize>> = Vec::new();
        for (start, span) in self.pieces[first..].iter().take_while(|(start, _)| *start < range.end) {
            let source = match span.exact {
                true => {
                    let from = range.start.max(*start) - start;
                    let to = range.end.min(start + span.text.len()) - start;
                    span.source.start + from..span.source.start + to
                }
                false => span.source.clone(),
            };
            match ranges.last_mut() {
                Some(last) if last.end == source.start => last.end = source.end,
                _ => ranges.push(source),
            }
        }
        ranges.into_iter().map(|range| source_range(&range)).collect()
    }
}

pub(super) fn source_range(range: &Range<usize>) -> pb::SourceRange {
    pb::SourceRange { start_utf8: range.start as u64, end_utf8: range.end as u64, xml_id: None }
}
