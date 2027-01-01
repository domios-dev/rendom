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

impl Default for TicketQueue {
    fn default() -> Self {
        static NEXT_QUEUE: AtomicU64 = AtomicU64::new(1);
        Self(NEXT_QUEUE.fetch_add(1, Ordering::Relaxed))
    }
}

impl TicketQueue {
    pub fn at(&self, number: u64) -> Ticket {
        Ticket {
            queue: self.0,
            number,
        }
    }
}

/// The answers produced by one submission in recording order.
#[derive(Debug, Default)]
pub struct Answers {
    pub stamps: Vec<u64>,
    pub packed_sizes: Vec<u64>,
}
