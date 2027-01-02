// Private stand-in for the subprocess that receives RENDOM's packed RGBA8 output.
// Used only through a per-child PATH. No encoding or colour conversion is done.
use std::env;
use std::fs::OpenOptions;
use std::io::{self, Write};
use std::path::Path;

fn main() -> io::Result<()> {
    let args: Vec<_> = env::args_os().skip(1).collect();
    let raw = args.windows(2).any(|pair| pair[0] == "-f" && pair[1] == "rawvideo");
    let rgba = args.windows(2).any(|pair| pair[0] == "-pix_fmt" && pair[1] == "rgba");
    let stdin = args.windows(2).any(|pair| pair[0] == "-i" && pair[1] == "pipe:0");
    let Some(dir) = env::var_os("RENDOM_STILL_SPOOL") else {
        return Err(io::Error::other("missing probe spool path"));
    };
    let Some(out) = args.last().map(Path::new) else {
        return Err(io::Error::other("missing path"));
    };
    if !raw || !rgba || !stdin || out.parent() != Some(Path::new(&dir)) {
        return Err(io::Error::other("only the private RENDOM RGBA pipe is supported"));
    }
    let mut file = OpenOptions::new().create_new(true).write(true).open(out)?;
    io::copy(&mut io::stdin().lock(), &mut file)?;
    file.flush()
}
