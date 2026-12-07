use std::ops::Range;

/// Maps rendered text back to the input it came from. The two are equal except where the
/// engine rendered other text in place of input text, such as a substitution's alias.
#[derive(Default)]
pub(crate) struct TextMap {
    /// Each replacement's rendered range and the input range it stands for, in order.
    replaced: Vec<(Range<usize>, Range<usize>)>,
}

impl TextMap {
    pub fn replace(&mut self, rendered: Range<usize>, input: Range<usize>) {
        self.replaced.push((rendered, input));
    }

    /// The input a rendered range came from; any part of a replacement maps to all of its input.
    pub fn input(&self, rendered: &Range<usize>) -> Range<usize> {
        self.point(rendered.start, false)..self.point(rendered.end, true)
    }

    /// An empty replacement at `at` lies after a range ending there and before one starting there.
    fn point(&self, at: usize, end: bool) -> usize {
        for (rendered, input) in self.replaced.iter().rev() {
            if at >= rendered.end && !(end && at == rendered.start) {
                return input.end + (at - rendered.end);
            }
            if at > rendered.start {
                return if end { input.end } else { input.start };
            }
            if at == rendered.start {
                return input.start;
            }
        }
        at
    }
}

#[cfg(test)]
mod tests {
    use super::TextMap;

    #[test]
    fn ranges_around_and_inside_replacements_map_to_input() {
        let mut map = TextMap::default();
        // Input "Pay 1 USD now" renders as "Pay one dollar now"; an empty alias follows.
        map.replace(4..14, 4..9);
        map.replace(18..18, 13..17);

        assert_eq!(map.input(&(0..3)), 0..3);
        assert_eq!(map.input(&(4..7)), 4..9);
        assert_eq!(map.input(&(8..14)), 4..9);
        assert_eq!(map.input(&(15..18)), 10..13);
        assert_eq!(map.input(&(18..20)), 17..19);
        assert_eq!(map.input(&(0..20)), 0..19);
    }
}
