use crate::{Error, Result};
use std::sync::atomic::{AtomicU64, Ordering};

/// A point in a queue. Completion includes every earlier point in that queue.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Ticket {
    queue: u64,
    number: u64,
}

impl Ticket {
    /// Whether this point covers the given ticket.
    pub fn includes(self, ticket: Self) -> bool {
        self.queue == ticket.queue && self.number >= ticket.number
    }

    pub fn number(self) -> u64 {
        self.number
    }
}

/// Issues tickets for one queue. Zero represents completion before its first submission.
pub struct TicketQueue(u64);

impl TicketQueue {
    pub fn new() -> Result<Self> {
        static NEXT_QUEUE: AtomicU64 = AtomicU64::new(1);
        take_queue_number(&NEXT_QUEUE).map(Self)
    }

    pub fn at(&self, number: u64) -> Ticket {
        Ticket {
            queue: self.0,
            number,
        }
    }
}

pub(crate) fn next_number(current: u64) -> Result<u64> {
    current.checked_add(1).ok_or_else(|| {
        Error::new(
            "gpu.ticket_overflow",
            "The queue has exhausted its ticket numbers",
            "Open a new graphics device.",
        )
    })
}

fn take_queue_number(next: &AtomicU64) -> Result<u64> {
    next.try_update(Ordering::Relaxed, Ordering::Relaxed, |value| {
        next_number(value).ok()
    })
    .map_err(|value| next_number(value).unwrap_err())
}

/// The answers produced by one submission in recording order.
#[derive(Debug, Default)]
pub struct Answers {
    pub stamps: Vec<u64>,
    pub packed_sizes: Vec<u64>,
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn exhausted_numbers_never_wrap() {
        assert_eq!(
            next_number(u64::MAX).unwrap_err().code,
            "gpu.ticket_overflow"
        );
        let next = AtomicU64::new(u64::MAX - 1);
        assert_eq!(take_queue_number(&next).unwrap(), u64::MAX - 1);
        assert_eq!(
            take_queue_number(&next).unwrap_err().code,
            "gpu.ticket_overflow"
        );
        assert_eq!(next.load(Ordering::Relaxed), u64::MAX);
    }
}
