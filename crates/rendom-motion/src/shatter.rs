//! Shatter: a stone is one piece until the blow reaches it, and from then on it is its parts.
//!
//! The table holds both: the whole stone as part 0 and its parts from 1 on ([`crate::fracture`]). So nothing is seen
//! before the blow, and a stone that it never reaches stays whole.

use crate::evaluate::{Needs, Step, Ticks, Window};
use crate::operator::{Operator, ParameterKind as P};
use rendom_core::attribute::Kind;
use rendom_core::{Error, Knob};

/// What the operator says about itself.
pub fn operator() -> Operator {
    Operator::engine(
        "shatter",
        "Shows each stone whole until \"at\" + break_after and its parts from then on; `scene motion add NAME break` makes both",
        &[
            ("size", Kind::Vec3),
            ("part", Kind::U32),
            ("break_after", Kind::I32),
        ],
        &[("size", Kind::Vec3)],
        &[(P::Time, Knob::moment("at", "the moment the blow strikes"))],
    )
}

pub(crate) fn step<'a>(needs: &Needs<'a>) -> Result<Step<'a>, Error> {
    let parts = needs.u32s("part")?;
    let after = needs.i32s("break_after")?;
    let at = i64::from(needs.tick("at"));
    let ticks = |of_parts: bool, others: i64| {
        let rows = parts.iter().zip(after);
        let one = |(part, after): (&u32, &i32)| match (*part != 0) == of_parts {
            true => at + i64::from(*after),
            false => others,
        };
        Ticks::Own(rows.map(one).collect())
    };
    Ok(Step::new(
        Window {
            // a whole stone is touched when it goes, a part no more once it is there
            from: ticks(false, i64::MIN),
            until: ticks(true, i64::MAX),
            ..Window::default()
        },
        move |row, _, mut now, tick| {
            let struck = i64::from(tick) >= at + i64::from(after[row]);
            if struck != (parts[row] != 0) {
                now.size = [0.0; 3];
            }
            now
        },
    ))
}
