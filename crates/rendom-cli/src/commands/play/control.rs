use super::{COMMANDS, PlayClock, ShotSpan, resolve_moment, usage_error};
use rendom_core::{Error, Failure, FilmTime};
use serde_json::{Value, json};
use std::io::{BufRead, BufReader, Read, Write};
use std::net::{Ipv4Addr, SocketAddrV4, TcpListener, TcpStream};
use std::time::{Duration, Instant};

pub(super) const DEFAULT_PORT: u16 = 47841;
const LIMIT: usize = 4096;
const TIMEOUT: Duration = Duration::from_secs(3);

fn usage(message: impl Into<String>) -> Error {
    usage_error(message, COMMANDS[0].usage)
}

fn unavailable(port: u16, error: impl std::fmt::Display) -> Error {
    Error::new(
        Failure::NotFound,
        "play.control",
        format!("play control on 127.0.0.1:{port} is unavailable: {error}"),
        "open rendom play or select its port with --port",
    )
}

fn address(port: u16) -> SocketAddrV4 {
    SocketAddrV4::new(Ipv4Addr::LOCALHOST, port)
}

pub(super) struct Request {
    at: Option<String>,
    paused: Option<bool>,
    loop_points: Option<String>,
}

impl Request {
    fn parse(bytes: &[u8]) -> Result<Self, Error> {
        let value: Value = serde_json::from_slice(bytes)
            .map_err(|error| usage(format!("invalid --tell object: {error}")))?;
        let object = value
            .as_object()
            .ok_or_else(|| usage("--tell needs a JSON object"))?;
        let mut request = Self {
            at: None,
            paused: None,
            loop_points: None,
        };
        for (name, value) in object {
            let text = || {
                value
                    .as_str()
                    .map(str::to_owned)
                    .ok_or_else(|| usage(format!("{name} needs a string")))
            };
            match name.as_str() {
                "at" => request.at = Some(text()?),
                "loop" => request.loop_points = Some(text()?),
                "paused" => {
                    request.paused = Some(
                        value
                            .as_bool()
                            .ok_or_else(|| usage("paused needs true or false"))?,
                    )
                }
                _ => return Err(usage(format!("unknown --tell field {name}"))),
            }
        }
        Ok(request)
    }

    pub fn apply(
        &self,
        clock: &mut PlayClock,
        span: &ShotSpan,
        time: &FilmTime,
        now: Instant,
    ) -> Result<bool, Error> {
        let seek = self
            .at
            .as_deref()
            .map(|at| resolve_moment(at, time))
            .transpose()?;
        let points = match self.loop_points.as_deref() {
            None => None,
            Some("clear") => Some((None, None)),
            Some(text) => {
                let (a, b) = text
                    .split_once("..")
                    .ok_or_else(|| usage("loop needs A..B or clear"))?;
                let first = resolve_moment(a, time)?;
                let last = resolve_moment(b, time)?;
                if first > last {
                    return Err(usage("loop start must be at or before its end"));
                }
                Some((
                    Some(span.playable(first, true)),
                    Some(span.playable(last, false)),
                ))
            }
        };
        if let Some((Some(first), Some(last))) = points
            && first > last
        {
            return Err(usage("loop must contain a playable frame"));
        }
        if let Some((first, last)) = points {
            clock.set_loop(first, last, now);
        }
        if let Some(frame) = seek {
            clock.seek(span.playable(frame, true), now);
        }
        if let Some(paused) = self.paused {
            clock.set_paused(paused, now);
        }
        Ok(seek.is_some() || self.paused.is_some() || points.is_some())
    }
}

pub(super) fn tell(port: u16, raw: &str) -> Result<Value, Error> {
    if raw.len() >= LIMIT {
        return Err(usage("--tell takes at most 4095 bytes"));
    }
    Request::parse(raw.as_bytes())?;
    // Send compact JSON so pretty-printed shell arguments are a single wire line.
    let payload: Value = serde_json::from_str(raw).map_err(|error| usage(error.to_string()))?;
    let connect = || -> std::io::Result<String> {
        let mut stream = TcpStream::connect_timeout(&address(port).into(), TIMEOUT)?;
        stream.set_read_timeout(Some(TIMEOUT))?;
        stream.set_write_timeout(Some(TIMEOUT))?;
        writeln!(stream, "{payload}")?;
        let mut answer = String::new();
        BufReader::new(stream)
            .take(LIMIT as u64)
            .read_line(&mut answer)?;
        Ok(answer)
    };
    let answer = connect().map_err(|error| unavailable(port, error))?;
    let value: Value = serde_json::from_str(&answer).map_err(|error| unavailable(port, error))?;
    if let Some(error) = value.get("error") {
        return Err(usage(
            error.as_str().unwrap_or("the window refused the request"),
        ));
    }
    Ok(value)
}

pub(super) struct Server {
    listener: TcpListener,
    client: Option<Client>,
}

struct Client {
    socket: TcpStream,
    input: Vec<u8>,
    deadline: Instant,
}

impl Server {
    pub fn bind(port: u16) -> Result<Self, Error> {
        let listener =
            TcpListener::bind(address(port)).map_err(|error| unavailable(port, error))?;
        listener
            .set_nonblocking(true)
            .map_err(|error| unavailable(port, error))?;
        Ok(Self {
            listener,
            client: None,
        })
    }

    pub fn poll(&mut self, now: Instant) -> Option<(TcpStream, Result<Request, Error>)> {
        if self
            .client
            .as_ref()
            .is_some_and(|client| client.deadline <= now)
        {
            self.client = None;
        }
        if self.client.is_none() {
            let (socket, _) = self.listener.accept().ok()?;
            socket.set_nonblocking(true).ok()?;
            self.client = Some(Client {
                socket,
                input: Vec::new(),
                deadline: now + TIMEOUT,
            });
        }
        let client = self.client.as_mut()?;
        let mut read = [0; LIMIT];
        match client.socket.read(&mut read[..LIMIT - client.input.len()]) {
            Ok(0) => {
                self.client = None;
                return None;
            }
            Ok(n) => client.input.extend_from_slice(&read[..n]),
            Err(error) if error.kind() == std::io::ErrorKind::WouldBlock => return None,
            Err(_) => {
                self.client = None;
                return None;
            }
        }
        let end = client.input.iter().position(|byte| *byte == b'\n');
        if end.is_none() && client.input.len() < LIMIT {
            return None;
        }
        let client = self.client.take()?;
        let request = end.map_or_else(
            || Err(usage("control request exceeds the line limit")),
            |end| Request::parse(&client.input[..end]),
        );
        Some((client.socket, request))
    }
}

pub(super) fn reply(mut socket: TcpStream, result: Result<Value, Error>) {
    let line = result.unwrap_or_else(|error| json!({"error": error.message}));
    let _ = writeln!(socket, "{line}");
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::commands::play::Cut;
    use rendom_core::{FrameRate, Strikes, Tick};

    #[test]
    fn tell_applies_a_complete_request_or_leaves_state_alone() {
        let now = Instant::now();
        let mut clock = PlayClock::new(0, 100, 24.0, true, None, now);
        let span = ShotSpan {
            name: "cut".into(),
            start_frame: 0,
            end_frame: 100,
            fps: 24.0,
            strikes: vec![],
            cuts: vec![Cut {
                name: "cut".into(),
                first: 0,
                end: 100,
            }],
        };
        let time = FilmTime {
            rate: FrameRate::new(24, 1).unwrap(),
            end: Tick(200_000),
            strikes: Strikes::default(),
        };
        let request = Request::parse(br#"{"at":"1.5s","paused":true,"loop":"24f..48f"}"#).unwrap();
        assert!(request.apply(&mut clock, &span, &time, now).unwrap());
        assert_eq!(
            (clock.current_frame(), clock.is_paused(), clock.range()),
            (36, true, (24, 48))
        );
        let reversed = Request::parse(br#"{"at":"2f","paused":false,"loop":"48f..24f"}"#).unwrap();
        assert!(reversed.apply(&mut clock, &span, &time, now).is_err());
        assert_eq!(
            (clock.current_frame(), clock.is_paused(), clock.range()),
            (36, true, (24, 48))
        );
        assert!(Request::parse(br#"{"position":12}"#).is_err());
    }
}
