//! Many moments of a form at once: each on a core of its own, and their questions together in one, because the way to the
//! card and back costs more than what the card does there.

use crate::{Baked, Form, Options, Said, bake_with};
use rendom_core::math::Vec3;
use rendom_core::{Error, Failure};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::mpsc::{Receiver, RecvTimeoutError, Sender, channel};
use std::time::Duration;

/// Moments that are baked at the same time (leave 4 cores free for the system and card).
fn at_once() -> usize {
    std::thread::available_parallelism()
        .map_or(8, usize::from)
        .saturating_sub(4)
        .max(1)
}
/// How long a question waits for those of the other moments.
const PATIENCE: Duration = Duration::from_millis(3);

/// A form that is another one at each moment. Moments are told by their number.
pub trait Forms {
    /// The answers to each question: what the form of this moment says of these places.
    fn ask(&mut self, questions: &[(usize, &[Vec3])]) -> Result<Vec<Vec<Said>>, Error>;

    /// Colours of places on the surface, each with its normal.
    fn paint(&mut self, moment: usize, places: &[(Vec3, Vec3)]) -> Result<Vec<Vec3>, Error>;

    /// `pattern_point` of places at a moment, asked only when `--pattern` is on.
    fn pattern(&mut self, _moment: usize, _places: &[Vec3]) -> Result<Vec<Vec3>, Error> {
        unreachable!("asked only when --pattern is requested")
    }

    /// Batched `pattern_point` across several moments; defaults to calling [`Forms::pattern`] one by one.
    fn pattern_many(&mut self, questions: &[(usize, &[Vec3])]) -> Result<Vec<Vec<Vec3>>, Error> {
        questions.iter().map(|&(moment, places)| self.pattern(moment, places)).collect()
    }
}

enum Word {
    Ask { who: usize, moment: usize, places: Vec<Vec3> },
    Paint { who: usize, moment: usize, places: Vec<(Vec3, Vec3)> },
    Pattern { who: usize, moment: usize, places: Vec<Vec3> },
    Step { moment: usize, text: String },
    Done { moment: usize, baked: Box<Result<Baked, Error>> },
}

enum Answer {
    Said(Vec<Said>),
    Colours(Vec<Vec3>),
    Patterns(Vec<Vec3>),
}

/// What a moment asks; the answer comes from the one thread that has the card.
struct Asker<'a> {
    who: usize,
    moment: usize,
    to: &'a Sender<Word>,
    from: &'a Receiver<Answer>,
}

/// The answer never comes when another moment has failed. That error is the one that is told.
fn silent() -> Error {
    Error::new(Failure::Engine, "form.stopped", "another moment of this form could not be baked", "look at the error of that one")
}

impl Form for Asker<'_> {
    fn ask(&mut self, places: &[Vec3]) -> Result<Vec<Said>, Error> {
        let word = Word::Ask { who: self.who, moment: self.moment, places: places.to_vec() };
        self.to.send(word).map_err(|_| silent())?;
        match self.from.recv() {
            Ok(Answer::Said(said)) => Ok(said),
            _ => Err(silent()),
        }
    }
}

/// Bakes the form at each moment, in its own box of `spaces`. `tell` hears of the steps with the number of the moment.
pub fn bake_all(
    forms: &mut dyn Forms,
    painted: bool,
    patterned: bool,
    spaces: &[[Vec3; 2]],
    options: &Options,
    tell: &mut dyn FnMut(usize, &str),
) -> Result<Vec<Baked>, Error> {
    let next = AtomicUsize::new(0);
    let mut all: Vec<Option<Baked>> = spaces.iter().map(|_| None).collect();
    let mut wrong = None;
    std::thread::scope(|scope| {
        let (to, words) = channel();
        let mut answers: Vec<Option<Sender<Answer>>> = Vec::new();
        for who in 0..at_once().min(spaces.len()) {
            let (reply, from) = channel();
            answers.push(Some(reply));
            let (to, next) = (to.clone(), &next);
            scope.spawn(move || {
                loop {
                    let moment = next.fetch_add(1, Ordering::Relaxed);
                    let Some(space) = spaces.get(moment) else { break };
                    let one = |to: &Sender<Word>| {
                        let mut form = Asker { who, moment, to, from: &from };
                        let mut paint = |places: &[(Vec3, Vec3)]| {
                            to.send(Word::Paint { who, moment, places: places.to_vec() }).map_err(|_| silent())?;
                            match from.recv() {
                                Ok(Answer::Colours(colours)) => Ok(colours),
                                _ => Err(silent()),
                            }
                        };
                        let mut pat = |places: &[Vec3]| {
                            to.send(Word::Pattern { who, moment, places: places.to_vec() }).map_err(|_| silent())?;
                            match from.recv() {
                                Ok(Answer::Patterns(patterns)) => Ok(patterns),
                                _ => Err(silent()),
                            }
                        };
                        let mut tell = |text: &str| drop(to.send(Word::Step { moment, text: text.into() }));
                        bake_with(&mut form, painted.then_some(&mut paint), patterned.then_some(&mut pat), *space, options, &mut tell)
                    };
                    let baked = Box::new(one(&to));
                    let failed = baked.is_err();
                    if to.send(Word::Done { moment, baked }).is_err() || failed {
                        break;
                    }
                }
            });
        }
        drop(to);
        let mut waiting: Vec<(usize, usize, Vec<Vec3>)> = Vec::new();
        let mut waiting_pat: Vec<(usize, usize, Vec<Vec3>)> = Vec::new();
        loop {
            let word = if waiting.is_empty() && waiting_pat.is_empty() {
                words.recv().map_err(RecvTimeoutError::from)
            } else {
                words.recv_timeout(PATIENCE)
            };
            let gone = match word {
                Ok(Word::Ask { who, moment, places }) => {
                    waiting.push((who, moment, places));
                    false
                }
                Ok(Word::Paint { who, moment, places }) => {
                    match forms.paint(moment, &places) {
                        Ok(colours) => {
                            if let Some(to) = &answers[who] {
                                let _ = to.send(Answer::Colours(colours));
                            }
                        }
                        Err(error) => {
                            wrong.get_or_insert(error);
                        }
                    }
                    false
                }
                Ok(Word::Pattern { who, moment, places }) => {
                    waiting_pat.push((who, moment, places));
                    false
                }
                Ok(Word::Step { moment, text }) => {
                    tell(moment, &text);
                    false
                }
                Ok(Word::Done { moment, baked }) => {
                    match *baked {
                        Ok(baked) => all[moment] = Some(baked),
                        Err(error) if error.code != "form.stopped" => {
                            wrong.get_or_insert(error);
                        }
                        Err(_) => {}
                    }
                    false
                }
                Err(RecvTimeoutError::Timeout) => true,
                Err(RecvTimeoutError::Disconnected) => break,
            };
            if wrong.is_some() {
                // who waits for an answer hears that none comes, and all threads end
                answers.iter_mut().for_each(|to| *to = None);
                waiting.clear();
                waiting_pat.clear();
                next.store(spaces.len(), Ordering::Relaxed);
                continue;
            }
            let total_waiting = waiting.len() + waiting_pat.len();
            if !waiting.is_empty() && (gone || total_waiting >= answers.len()) {
                let questions: Vec<(usize, &[Vec3])> = waiting.iter().map(|(_, moment, places)| (*moment, &places[..])).collect();
                match forms.ask(&questions) {
                    Ok(said) => {
                        for ((who, ..), said) in waiting.iter().zip(said) {
                            if let Some(to) = &answers[*who] {
                                let _ = to.send(Answer::Said(said));
                            }
                        }
                    }
                    Err(error) => {
                        wrong.get_or_insert(error);
                        answers.iter_mut().for_each(|to| *to = None);
                    }
                }
                waiting.clear();
            }
            if wrong.is_none() && !waiting_pat.is_empty() && (gone || total_waiting >= answers.len()) {
                let questions: Vec<(usize, &[Vec3])> = waiting_pat.iter().map(|(_, moment, places)| (*moment, &places[..])).collect();
                match forms.pattern_many(&questions) {
                    Ok(pats) => {
                        for ((who, ..), pat) in waiting_pat.iter().zip(pats) {
                            if let Some(to) = &answers[*who] {
                                let _ = to.send(Answer::Patterns(pat));
                            }
                        }
                    }
                    Err(error) => {
                        wrong.get_or_insert(error);
                        answers.iter_mut().for_each(|to| *to = None);
                    }
                }
                waiting_pat.clear();
            }
        }
    });
    match wrong {
        Some(error) => Err(error),
        None => all.into_iter().map(|one| one.ok_or_else(silent)).collect(),
    }
}
