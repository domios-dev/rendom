//! Pluggable farm object store: shared folder (`DirStore`, default) or S3-compatible HTTP (`S3Store`).
//!
//! Zero external HTTP/crypto crate dependencies: `S3Store` implements HTTP/1.1 + AWS SigV4
//! directly on `std::net::TcpStream` and `rendom_core::Digest` (SHA-256).
//! No endpoints, credentials, or machine names live in the repository.

use super::types::{StoreConfig, now_secs};
use rendom_core::{Digest, Error, Failure};
use std::collections::BTreeMap;
use std::fs;
use std::io::{BufRead, BufReader, Read, Write};
use std::net::TcpStream;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::time::{Duration, UNIX_EPOCH};

#[derive(Debug, Clone)]
pub struct StoreObject {
    pub key: String,
    #[allow(dead_code)]
    pub size: u64,
    pub last_modified_s: f64,
}

pub trait FarmStore: Send + Sync {
    fn kind(&self) -> &'static str;
    fn put_bytes(&self, key: &str, data: &[u8]) -> Result<(), Error>;
    fn put_file(&self, key: &str, src: &Path) -> Result<(), Error>;
    fn get_bytes(&self, key: &str) -> Result<Option<Vec<u8>>, Error>;
    fn get_file(&self, key: &str, dst: &Path) -> Result<bool, Error>;
    fn head_size(&self, key: &str) -> Result<Option<u64>, Error>;
    fn delete(&self, key: &str) -> Result<(), Error>;
    fn list_prefix(&self, prefix: &str) -> Result<Vec<StoreObject>, Error>;
}

fn store_err(code: &str, msg: impl Into<String>, next: impl Into<String>) -> Error {
    Error::new(Failure::Engine, code, msg.into(), next.into())
}

fn validate_key(key: &str) -> Result<(), Error> {
    if key.is_empty()
        || key.starts_with('/')
        || key.contains('\\')
        || key.contains(':')
        || key.split('/').any(|p| p.is_empty() || p == "." || p == "..")
    {
        return Err(Error::new(
            Failure::Refused,
            "farm.bad_key",
            format!("invalid store key \"{key}\""),
            "use relative forward-slash store keys without '..'",
        ));
    }
    Ok(())
}

/// Open a configured store (`dir` or `s3`).
pub fn open_store(cfg: &StoreConfig) -> Result<Box<dyn FarmStore>, Error> {
    match cfg.kind.as_str() {
        "dir" => {
            let root = cfg.dir.as_deref().ok_or_else(|| {
                Error::new(
                    Failure::Usage,
                    "farm.store_missing",
                    "shared-folder store requires a directory path",
                    "pass --store <DIR> or set RENDOM_FARM_STORE",
                )
            })?;
            Ok(Box::new(DirStore::open(Path::new(root))?))
        }
        "s3" => Ok(Box::new(S3Store::open(cfg)?)),
        other => Err(Error::new(
            Failure::Usage,
            "farm.bad_store",
            format!("unknown farm store kind \"{other}\""),
            "use kind \"dir\" (shared folder) or \"s3\" (S3-compatible object store)",
        )),
    }
}

// ============================================================================
// 1. Shared-folder store (default — works anywhere without a server)
// ============================================================================

pub struct DirStore {
    root: PathBuf,
}

impl DirStore {
    pub fn open(root: &Path) -> Result<Self, Error> {
        fs::create_dir_all(root).map_err(|e| {
            store_err(
                "farm.store_io",
                format!("cannot open farm folder \"{}\": {e}", root.display()),
                "check that the shared folder is reachable and writable",
            )
        })?;
        Ok(Self {
            root: root.to_path_buf(),
        })
    }

    fn path_for(&self, key: &str) -> Result<PathBuf, Error> {
        validate_key(key)?;
        Ok(self.root.join(key))
    }
}

impl FarmStore for DirStore {
    fn kind(&self) -> &'static str {
        "dir"
    }

    fn put_bytes(&self, key: &str, data: &[u8]) -> Result<(), Error> {
        let dst = self.path_for(key)?;
        if let Some(parent) = dst.parent() {
            fs::create_dir_all(parent).map_err(|e| {
                store_err("farm.store_io", format!("cannot create folder for {key}: {e}"), "check folder permissions")
            })?;
        }
        let tmp = dst.with_extension(format!(
            "part.{}.{}",
            std::process::id(),
            (now_secs() * 1e6) as u64
        ));
        fs::write(&tmp, data).map_err(|e| {
            let _ = fs::remove_file(&tmp);
            store_err("farm.store_io", format!("cannot write {key}: {e}"), "check disk space")
        })?;
        rendom_files::replace(&tmp, &dst).map_err(|e| {
            let _ = fs::remove_file(&tmp);
            store_err("farm.store_io", format!("cannot place {key}: {e}"), "check folder permissions")
        })
    }

    fn put_file(&self, key: &str, src: &Path) -> Result<(), Error> {
        let dst = self.path_for(key)?;
        if let Some(parent) = dst.parent() {
            fs::create_dir_all(parent).map_err(|e| {
                store_err("farm.store_io", format!("cannot create folder for {key}: {e}"), "check folder permissions")
            })?;
        }
        let tmp = dst.with_extension(format!(
            "part.{}.{}",
            std::process::id(),
            (now_secs() * 1e6) as u64
        ));
        fs::copy(src, &tmp).map_err(|e| {
            let _ = fs::remove_file(&tmp);
            store_err("farm.store_io", format!("cannot copy to {key}: {e}"), "check disk space")
        })?;
        rendom_files::replace(&tmp, &dst).map_err(|e| {
            let _ = fs::remove_file(&tmp);
            store_err("farm.store_io", format!("cannot place {key}: {e}"), "check folder permissions")
        })
    }

    fn get_bytes(&self, key: &str) -> Result<Option<Vec<u8>>, Error> {
        let path = self.path_for(key)?;
        match fs::read(&path) {
            Ok(b) => Ok(Some(b)),
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(None),
            Err(e) => Err(store_err("farm.store_io", format!("cannot read {key}: {e}"), "retry or check store")),
        }
    }

    fn get_file(&self, key: &str, dst: &Path) -> Result<bool, Error> {
        let path = self.path_for(key)?;
        if !path.is_file() {
            return Ok(false);
        }
        if let Some(parent) = dst.parent() {
            fs::create_dir_all(parent).map_err(|e| {
                store_err("farm.store_io", format!("cannot create parent for {}: {e}", dst.display()), "check path")
            })?;
        }
        let tmp = dst.with_extension(format!(
            "part.{}.{}",
            std::process::id(),
            (now_secs() * 1e6) as u64
        ));
        fs::copy(&path, &tmp).map_err(|e| {
            let _ = fs::remove_file(&tmp);
            store_err("farm.store_io", format!("cannot fetch {key}: {e}"), "check disk space")
        })?;
        rendom_files::replace(&tmp, dst).map_err(|e| {
            let _ = fs::remove_file(&tmp);
            store_err("farm.store_io", format!("cannot place {}: {e}", dst.display()), "check destination")
        })?;
        Ok(true)
    }

    fn head_size(&self, key: &str) -> Result<Option<u64>, Error> {
        let path = self.path_for(key)?;
        match fs::metadata(&path) {
            Ok(m) if m.is_file() => Ok(Some(m.len())),
            Ok(_) => Ok(None),
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(None),
            Err(e) => Err(store_err("farm.store_io", format!("cannot stat {key}: {e}"), "check store")),
        }
    }

    fn delete(&self, key: &str) -> Result<(), Error> {
        let path = self.path_for(key)?;
        match fs::remove_file(&path) {
            Ok(()) => Ok(()),
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(()),
            Err(e) => Err(store_err("farm.store_io", format!("cannot remove {key}: {e}"), "check permissions")),
        }
    }

    fn list_prefix(&self, prefix: &str) -> Result<Vec<StoreObject>, Error> {
        let mut out = Vec::new();
        if !self.root.exists() {
            return Ok(out);
        }
        let start = if prefix.is_empty() {
            self.root.clone()
        } else {
            let trimmed = prefix.trim_end_matches('/');
            let cand = self.root.join(trimmed);
            if cand.is_dir() {
                cand
            } else {
                cand.parent().unwrap_or(&self.root).to_path_buf()
            }
        };
        if !start.exists() {
            return Ok(out);
        }
        let mut stack = vec![start];
        while let Some(dir) = stack.pop() {
            let Ok(rd) = fs::read_dir(&dir) else { continue };
            for entry in rd.flatten() {
                let path = entry.path();
                let Ok(meta) = entry.metadata() else { continue };
                if meta.is_dir() {
                    stack.push(path);
                } else if meta.is_file() {
                    let name = path.file_name().and_then(|n| n.to_str()).unwrap_or("");
                    if name.contains(".part.") {
                        continue;
                    }
                    let Ok(rel) = path.strip_prefix(&self.root) else { continue };
                    let key = rel.to_string_lossy().replace('\\', "/");
                    if key.starts_with(prefix) {
                        let mtime = meta
                            .modified()
                            .ok()
                            .and_then(|t| t.duration_since(UNIX_EPOCH).ok())
                            .map(|d| d.as_secs_f64())
                            .unwrap_or(0.0);
                        out.push(StoreObject {
                            key,
                            size: meta.len(),
                            last_modified_s: mtime,
                        });
                    }
                }
            }
        }
        out.sort_by(|a, b| a.key.cmp(&b.key));
        Ok(out)
    }
}

// ============================================================================
// 2. S3-compatible HTTP/1.1 + AWS SigV4 store (pure stdlib + rendom_core::Digest)
// ============================================================================

pub struct S3Store {
    host: String,
    port: u16,
    host_header: String,
    bucket: String,
    prefix: String,
    region: String,
    access_key: String,
    secret_key: String,
}

fn run_secret_cmd(argv: &[String], what: &str) -> Result<String, Error> {
    if argv.is_empty() {
        return Err(store_err("farm.s3_auth", format!("empty {what} command"), "check farm config"));
    }
    let out = Command::new(&argv[0]).args(&argv[1..]).output().map_err(|e| {
        store_err(
            "farm.s3_auth",
            format!("failed to run {what} helper: {e}"),
            "verify the credential command in your external farm config",
        )
    })?;
    if !out.status.success() {
        return Err(store_err(
            "farm.s3_auth",
            format!("{what} helper exited with code {}", out.status.code().unwrap_or(-1)),
            "retry in a few seconds if the local secret store is busy",
        ));
    }
    Ok(String::from_utf8_lossy(&out.stdout).trim().to_owned())
}

fn parse_http_endpoint(endpoint: &str) -> Result<(String, u16, String), Error> {
    let rest = endpoint.strip_prefix("http://").ok_or_else(|| {
        Error::new(
            Failure::Usage,
            "farm.s3_endpoint",
            "S3 endpoint must use http://host:port (for private network object stores)",
            "set endpoint to http://<host>:<port> in RENDOM_FARM_S3_ENDPOINT or farm config",
        )
    })?;
    let authority = rest.split('/').next().unwrap_or("");
    if authority.is_empty() {
        return Err(Error::new(
            Failure::Usage,
            "farm.s3_endpoint",
            "empty host in S3 endpoint",
            "set endpoint to http://<host>:<port>",
        ));
    }
    let (host, port) = if let Some((h, p)) = authority.rsplit_once(':') {
        let port: u16 = p.parse().map_err(|_| {
            Error::new(
                Failure::Usage,
                "farm.s3_endpoint",
                format!("invalid port in endpoint \"{authority}\""),
                "use http://<host>:<port>",
            )
        })?;
        (h.to_owned(), port)
    } else {
        (authority.to_owned(), 80)
    };
    let host_header = if port == 80 {
        host.clone()
    } else {
        format!("{host}:{port}")
    };
    Ok((host, port, host_header))
}

impl S3Store {
    pub fn open(cfg: &StoreConfig) -> Result<Self, Error> {
        let endpoint = cfg
            .endpoint
            .clone()
            .or_else(|| std::env::var("RENDOM_FARM_S3_ENDPOINT").ok())
            .ok_or_else(|| {
                Error::new(
                    Failure::Usage,
                    "farm.s3_config",
                    "missing S3 endpoint",
                    "set RENDOM_FARM_S3_ENDPOINT or endpoint in an external farm config file",
                )
            })?;
        let bucket = cfg
            .bucket
            .clone()
            .or_else(|| std::env::var("RENDOM_FARM_S3_BUCKET").ok())
            .ok_or_else(|| {
                Error::new(
                    Failure::Usage,
                    "farm.s3_config",
                    "missing S3 bucket",
                    "set RENDOM_FARM_S3_BUCKET or bucket in an external farm config file",
                )
            })?;
        let region = cfg
            .region
            .clone()
            .or_else(|| std::env::var("RENDOM_FARM_S3_REGION").ok())
            .unwrap_or_else(|| "us-east-1".into());
        let prefix = cfg.normalized_prefix();

        let (host, port, host_header) = parse_http_endpoint(&endpoint)?;

        // Credentials from env -> direct config -> external secret command (with brief vault-busy retries).
        let (access_key, secret_key) = Self::resolve_creds(cfg)?;

        Ok(Self {
            host,
            port,
            host_header,
            bucket,
            prefix,
            region,
            access_key,
            secret_key,
        })
    }

    fn resolve_creds(cfg: &StoreConfig) -> Result<(String, String), Error> {
        if let (Ok(ak), Ok(sk)) = (
            std::env::var("RENDOM_FARM_S3_ACCESS_KEY"),
            std::env::var("RENDOM_FARM_S3_SECRET_KEY"),
        ) && !ak.is_empty()
            && !sk.is_empty()
        {
            return Ok((ak, sk));
        }
        if let (Some(ak), Some(sk)) = (&cfg.access_key, &cfg.secret_key)
            && !ak.is_empty()
            && !sk.is_empty()
        {
            return Ok((ak.clone(), sk.clone()));
        }
        if let (Some(ak_cmd), Some(sk_cmd)) = (&cfg.access_key_cmd, &cfg.secret_key_cmd) {
            for attempt in 0..5 {
                if let Some(sync_cmd) = &cfg.sync_cmd {
                    let _ = run_secret_cmd(sync_cmd, "vault sync");
                }
                match (
                    run_secret_cmd(ak_cmd, "access key"),
                    run_secret_cmd(sk_cmd, "secret key"),
                ) {
                    (Ok(ak), Ok(sk)) if !ak.is_empty() && !sk.is_empty() => return Ok((ak, sk)),
                    (Err(_), _) | (_, Err(_)) | _ if attempt < 4 => {
                        std::thread::sleep(Duration::from_secs(2 + attempt as u64));
                    }
                    (Err(e), _) | (_, Err(e)) => return Err(e),
                    _ => {
                        return Err(store_err(
                            "farm.s3_auth",
                            "credential helper returned empty key",
                            "verify local secret store has farm credentials",
                        ));
                    }
                }
            }
        }
        Err(Error::new(
            Failure::Usage,
            "farm.s3_auth",
            "missing S3 credentials",
            "set RENDOM_FARM_S3_ACCESS_KEY and RENDOM_FARM_S3_SECRET_KEY, or configure credential helpers in an external farm config file",
        ))
    }

    fn full_key(&self, key: &str) -> String {
        format!("{}{}", self.prefix, key.trim_start_matches('/'))
    }

    fn sign_headers(
        &self,
        method: &str,
        canonical_uri: &str,
        canonical_query: &str,
        payload_hash: &str,
        content_len: Option<u64>,
    ) -> (String, String, String) {
        let (amz_date, date_stamp) = utc_iso8601_basic();
        let mut signed = BTreeMap::new();
        signed.insert("host", self.host_header.as_str());
        signed.insert("x-amz-content-sha256", payload_hash);
        signed.insert("x-amz-date", amz_date.as_str());

        let mut canonical_headers = String::new();
        let mut signed_names = Vec::new();
        for (k, v) in &signed {
            canonical_headers.push_str(k);
            canonical_headers.push(':');
            canonical_headers.push_str(v.trim());
            canonical_headers.push('\n');
            signed_names.push(*k);
        }
        let signed_headers_str = signed_names.join(";");
        let canonical_request = format!(
            "{method}\n{canonical_uri}\n{canonical_query}\n{canonical_headers}\n{signed_headers_str}\n{payload_hash}"
        );
        let scope = format!("{date_stamp}/{}/s3/aws4_request", self.region);
        let string_to_sign = format!(
            "AWS4-HMAC-SHA256\n{amz_date}\n{scope}\n{}",
            hex_lower(&Digest::of(canonical_request.as_bytes()).0)
        );
        let k_date = hmac_sha256(format!("AWS4{}", self.secret_key).as_bytes(), date_stamp.as_bytes());
        let k_region = hmac_sha256(&k_date, self.region.as_bytes());
        let k_service = hmac_sha256(&k_region, b"s3");
        let k_signing = hmac_sha256(&k_service, b"aws4_request");
        let sig = hex_lower(&hmac_sha256(&k_signing, string_to_sign.as_bytes()));
        let auth = format!(
            "AWS4-HMAC-SHA256 Credential={}/{scope}, SignedHeaders={signed_headers_str}, Signature={sig}",
            self.access_key
        );

        let target = if canonical_query.is_empty() {
            canonical_uri.to_owned()
        } else {
            format!("{canonical_uri}?{canonical_query}")
        };
        let mut req = format!(
            "{method} {target} HTTP/1.1\r\nHost: {}\r\nx-amz-date: {amz_date}\r\nx-amz-content-sha256: {payload_hash}\r\nAuthorization: {auth}\r\nConnection: close\r\n",
            self.host_header
        );
        if let Some(len) = content_len {
            req.push_str(&format!("Content-Length: {len}\r\n"));
        }
        req.push_str("\r\n");
        (req, amz_date, auth)
    }

    fn request_raw(
        &self,
        method: &str,
        uri: &str,
        query: &str,
        body: Option<&[u8]>,
        stream_file: Option<(&Path, u64, &str)>,
    ) -> Result<(u16, BTreeMap<String, String>, Vec<u8>), Error> {
        let mut last_err = None;
        for attempt in 0..3 {
            match self.request_once(method, uri, query, body, stream_file) {
                Ok(resp) if resp.0 < 500 => return Ok(resp),
                Ok(resp) => {
                    last_err = Some(store_err(
                        "farm.s3_http",
                        format!("S3 {method} {uri} returned HTTP {}", resp.0),
                        "retry shortly; check object store health",
                    ));
                }
                Err(e) => last_err = Some(e),
            }
            if attempt < 2 {
                std::thread::sleep(Duration::from_millis(400 * (attempt as u64 + 1)));
            }
        }
        Err(last_err.unwrap())
    }

    fn request_once(
        &self,
        method: &str,
        uri: &str,
        query: &str,
        body: Option<&[u8]>,
        stream_file: Option<(&Path, u64, &str)>,
    ) -> Result<(u16, BTreeMap<String, String>, Vec<u8>), Error> {
        let (payload_hash, content_len) = if let Some((_, sz, sha)) = stream_file {
            (sha.to_owned(), Some(sz))
        } else if let Some(b) = body {
            (hex_lower(&Digest::of(b).0), Some(b.len() as u64))
        } else {
            (
                "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855".to_owned(),
                if method == "PUT" { Some(0) } else { None },
            )
        };
        let (header_block, _, _) = self.sign_headers(method, uri, query, &payload_hash, content_len);
        let addr = format!("{}:{}", self.host, self.port);
        let mut stream = TcpStream::connect(&addr).map_err(|e| {
            store_err(
                "farm.s3_connect",
                format!("cannot reach object store at {addr}: {e}"),
                "check network connectivity and endpoint setting",
            )
        })?;
        let _ = stream.set_read_timeout(Some(Duration::from_secs(120)));
        let _ = stream.set_write_timeout(Some(Duration::from_secs(120)));

        stream.write_all(header_block.as_bytes()).map_err(|e| {
            store_err("farm.s3_io", format!("failed sending S3 header: {e}"), "retry")
        })?;
        if let Some((path, _, _)) = stream_file {
            let mut f = fs::File::open(path).map_err(|e| {
                store_err("farm.s3_io", format!("cannot open {} for upload: {e}", path.display()), "check file")
            })?;
            let mut buf = vec![0u8; 256 * 1024];
            loop {
                let n = f.read(&mut buf).map_err(|e| {
                    store_err("farm.s3_io", format!("read failed during upload: {e}"), "retry")
                })?;
                if n == 0 {
                    break;
                }
                stream.write_all(&buf[..n]).map_err(|e| {
                    store_err("farm.s3_io", format!("socket write failed during upload: {e}"), "retry")
                })?;
            }
        } else if let Some(b) = body {
            stream.write_all(b).map_err(|e| {
                store_err("farm.s3_io", format!("failed sending S3 body: {e}"), "retry")
            })?;
        }
        let _ = stream.flush();

        let mut reader = BufReader::with_capacity(64 * 1024, stream);
        let (status, headers) = read_http_head(&mut reader)?;
        if method == "HEAD" {
            return Ok((status, headers, Vec::new()));
        }
        let body_bytes = read_http_body(&mut reader, &headers)?;
        Ok((status, headers, body_bytes))
    }

    fn get_to_file_once(&self, uri: &str, dst: &Path) -> Result<bool, Error> {
        let empty_sha = "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855";
        let (header_block, _, _) = self.sign_headers("GET", uri, "", empty_sha, None);
        let addr = format!("{}:{}", self.host, self.port);
        let mut stream = TcpStream::connect(&addr).map_err(|e| {
            store_err("farm.s3_connect", format!("cannot reach object store at {addr}: {e}"), "check network")
        })?;
        let _ = stream.set_read_timeout(Some(Duration::from_secs(120)));
        let _ = stream.set_write_timeout(Some(Duration::from_secs(60)));
        stream.write_all(header_block.as_bytes()).map_err(|e| {
            store_err("farm.s3_io", format!("failed sending GET: {e}"), "retry")
        })?;
        let _ = stream.flush();

        let mut reader = BufReader::with_capacity(256 * 1024, stream);
        let (status, headers) = read_http_head(&mut reader)?;
        if status == 404 {
            return Ok(false);
        }
        if status != 200 {
            return Err(store_err("farm.s3_http", format!("S3 GET {uri} returned HTTP {status}"), "retry"));
        }
        if let Some(parent) = dst.parent() {
            fs::create_dir_all(parent).map_err(|e| {
                store_err("farm.store_io", format!("cannot create parent for {}: {e}", dst.display()), "check path")
            })?;
        }
        let tmp = dst.with_extension(format!(
            "part.{}.{}",
            std::process::id(),
            (now_secs() * 1e6) as u64
        ));
        let write_res = (|| -> Result<(), Error> {
            let mut out = fs::File::create(&tmp).map_err(|e| {
                store_err("farm.store_io", format!("cannot create temp file {}: {e}", tmp.display()), "check disk")
            })?;
            stream_http_body(&mut reader, &headers, &mut out)?;
            out.flush().map_err(|e| store_err("farm.store_io", format!("flush failed: {e}"), "check disk"))?;
            Ok(())
        })();
        if let Err(e) = write_res {
            let _ = fs::remove_file(&tmp);
            return Err(e);
        }
        rendom_files::replace(&tmp, dst).map_err(|e| {
            let _ = fs::remove_file(&tmp);
            store_err("farm.store_io", format!("cannot place {}: {e}", dst.display()), "check path")
        })?;
        Ok(true)
    }
}

impl FarmStore for S3Store {
    fn kind(&self) -> &'static str {
        "s3"
    }

    fn put_bytes(&self, key: &str, data: &[u8]) -> Result<(), Error> {
        validate_key(key)?;
        let uri = format!("/{}/{}", uri_encode_path(&self.bucket), uri_encode_path(&self.full_key(key)));
        let (status, _, _) = self.request_raw("PUT", &uri, "", Some(data), None)?;
        if status == 200 || status == 201 || status == 204 {
            Ok(())
        } else {
            Err(store_err("farm.s3_http", format!("S3 PUT {key} failed with HTTP {status}"), "check bucket permissions"))
        }
    }

    fn put_file(&self, key: &str, src: &Path) -> Result<(), Error> {
        validate_key(key)?;
        let meta = fs::metadata(src).map_err(|e| {
            store_err("farm.store_io", format!("cannot stat {}: {e}", src.display()), "check file")
        })?;
        let sha = sha256_file_hex(src)?;
        let uri = format!("/{}/{}", uri_encode_path(&self.bucket), uri_encode_path(&self.full_key(key)));
        let (status, _, _) = self.request_raw("PUT", &uri, "", None, Some((src, meta.len(), &sha)))?;
        if status == 200 || status == 201 || status == 204 {
            Ok(())
        } else {
            Err(store_err("farm.s3_http", format!("S3 PUT file {key} failed with HTTP {status}"), "check bucket permissions"))
        }
    }

    fn get_bytes(&self, key: &str) -> Result<Option<Vec<u8>>, Error> {
        validate_key(key)?;
        let uri = format!("/{}/{}", uri_encode_path(&self.bucket), uri_encode_path(&self.full_key(key)));
        let (status, _, body) = self.request_raw("GET", &uri, "", None, None)?;
        if status == 404 {
            Ok(None)
        } else if status == 200 {
            Ok(Some(body))
        } else {
            Err(store_err("farm.s3_http", format!("S3 GET {key} failed with HTTP {status}"), "check store"))
        }
    }

    fn get_file(&self, key: &str, dst: &Path) -> Result<bool, Error> {
        validate_key(key)?;
        let uri = format!("/{}/{}", uri_encode_path(&self.bucket), uri_encode_path(&self.full_key(key)));
        let mut last_err = None;
        for attempt in 0..3 {
            match self.get_to_file_once(&uri, dst) {
                Ok(found) => return Ok(found),
                Err(e) => last_err = Some(e),
            }
            if attempt < 2 {
                std::thread::sleep(Duration::from_millis(400 * (attempt as u64 + 1)));
            }
        }
        Err(last_err.unwrap())
    }

    fn head_size(&self, key: &str) -> Result<Option<u64>, Error> {
        validate_key(key)?;
        let uri = format!("/{}/{}", uri_encode_path(&self.bucket), uri_encode_path(&self.full_key(key)));
        let (status, headers, _) = self.request_raw("HEAD", &uri, "", None, None)?;
        if status == 404 {
            Ok(None)
        } else if status == 200 {
            let sz = headers
                .get("content-length")
                .and_then(|s| s.parse::<u64>().ok())
                .unwrap_or(0);
            Ok(Some(sz))
        } else {
            Err(store_err("farm.s3_http", format!("S3 HEAD {key} failed with HTTP {status}"), "check store"))
        }
    }

    fn delete(&self, key: &str) -> Result<(), Error> {
        validate_key(key)?;
        let uri = format!("/{}/{}", uri_encode_path(&self.bucket), uri_encode_path(&self.full_key(key)));
        let (status, _, _) = self.request_raw("DELETE", &uri, "", None, None)?;
        if status == 204 || status == 200 || status == 404 {
            Ok(())
        } else {
            Err(store_err("farm.s3_http", format!("S3 DELETE {key} failed with HTTP {status}"), "check permissions"))
        }
    }

    fn list_prefix(&self, prefix: &str) -> Result<Vec<StoreObject>, Error> {
        let full_pref = self.full_key(prefix);
        let uri = format!("/{}", uri_encode_path(&self.bucket));
        let mut out = Vec::new();
        let mut token: Option<String> = None;
        loop {
            // Canonical query parameters MUST be sorted lexicographically by parameter name for SigV4.
            let mut params: Vec<(&str, String)> = vec![
                ("list-type", "2".into()),
                ("prefix", uri_encode_component(&full_pref)),
            ];
            if let Some(t) = &token {
                params.push(("continuation-token", uri_encode_component(t)));
            }
            params.sort_by(|a, b| a.0.cmp(b.0));
            let query = params
                .iter()
                .map(|(k, v)| format!("{k}={v}"))
                .collect::<Vec<_>>()
                .join("&");
            let (status, _, body) = self.request_raw("GET", &uri, &query, None, None)?;
            if status != 200 {
                return Err(store_err(
                    "farm.s3_http",
                    format!("S3 ListObjectsV2 failed with HTTP {status}"),
                    "check bucket and prefix permissions",
                ));
            }
            let xml = String::from_utf8_lossy(&body);
            let (mut page, next_tok) = parse_list_v2_xml(&xml, &self.prefix);
            out.append(&mut page);
            match next_tok {
                Some(t) if !t.is_empty() => token = Some(t),
                _ => break,
            }
        }
        out.sort_by(|a, b| a.key.cmp(&b.key));
        Ok(out)
    }
}

// ============================================================================
// HTTP / SigV4 / XML helpers (pure stdlib)
// ============================================================================

pub fn sha256_file_hex(path: &Path) -> Result<String, Error> {
    let bytes = fs::read(path).map_err(|e| {
        store_err("farm.store_io", format!("cannot read {} for hash: {e}", path.display()), "check file")
    })?;
    Ok(hex_lower(&Digest::of(&bytes).0))
}

pub fn hex_lower(bytes: &[u8]) -> String {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let mut s = String::with_capacity(bytes.len() * 2);
    for &b in bytes {
        s.push(HEX[(b >> 4) as usize] as char);
        s.push(HEX[(b & 0xf) as usize] as char);
    }
    s
}

/// RFC 2104 HMAC-SHA256 over `rendom_core::Digest::of` (zero external crypto crates).
pub fn hmac_sha256(key: &[u8], data: &[u8]) -> [u8; 32] {
    let mut k_block = [0u8; 64];
    if key.len() > 64 {
        let h = Digest::of(key).0;
        k_block[..32].copy_from_slice(&h);
    } else {
        k_block[..key.len()].copy_from_slice(key);
    }
    let mut inner = Vec::with_capacity(64 + data.len());
    for b in k_block {
        inner.push(b ^ 0x36);
    }
    inner.extend_from_slice(data);
    let inner_hash = Digest::of(&inner).0;

    let mut outer = Vec::with_capacity(64 + 32);
    for b in k_block {
        outer.push(b ^ 0x5c);
    }
    outer.extend_from_slice(&inner_hash);
    Digest::of(&outer).0
}

fn uri_encode_component(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    for b in s.bytes() {
        if b.is_ascii_alphanumeric() || matches!(b, b'-' | b'_' | b'.' | b'~') {
            out.push(b as char);
        } else {
            out.push_str(&format!("%{:02X}", b));
        }
    }
    out
}

fn uri_encode_path(s: &str) -> String {
    s.split('/')
        .map(uri_encode_component)
        .collect::<Vec<_>>()
        .join("/")
}

/// UTC timestamp as `(YYYYMMDDTHHMMSSZ, YYYYMMDD)` via Howard Hinnant's civil-from-days algorithm.
pub fn utc_iso8601_basic() -> (String, String) {
    let secs = std::time::SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0);
    let (y, m, d, hh, mm, ss) = civil_from_unix(secs);
    let date = format!("{y:04}{m:02}{d:02}");
    let full = format!("{date}T{hh:02}{mm:02}{ss:02}Z");
    (full, date)
}

fn civil_from_unix(secs: u64) -> (i64, u32, u32, u32, u32, u32) {
    let days = (secs / 86_400) as i64;
    let rem = secs % 86_400;
    let hh = (rem / 3600) as u32;
    let mm = ((rem % 3600) / 60) as u32;
    let ss = (rem % 60) as u32;
    let z = days + 719_468;
    let era = if z >= 0 { z } else { z - 146_096 } / 146_097;
    let doe = (z - era * 146_097) as u64;
    let yoe = (doe - doe / 1460 + doe / 36524 - doe / 146_096) / 365;
    let y = yoe as i64 + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = (doy - (153 * mp + 2) / 5 + 1) as u32;
    let m = (if mp < 10 { mp + 3 } else { mp - 9 }) as u32;
    let y = y + if m <= 2 { 1 } else { 0 };
    (y, m, d, hh, mm, ss)
}

fn unix_from_iso8601(s: &str) -> f64 {
    // Format: 2026-12-28T15:30:12.123Z
    let b = s.as_bytes();
    if b.len() < 19 {
        return 0.0;
    }
    let parse_i = |r: std::ops::Range<usize>| s.get(r).and_then(|x| x.parse::<i64>().ok()).unwrap_or(0);
    let y = parse_i(0..4);
    let m = parse_i(5..7);
    let d = parse_i(8..10);
    let hh = parse_i(11..13);
    let mm = parse_i(14..16);
    let ss = parse_i(17..19);
    let y_adj = y - if m <= 2 { 1 } else { 0 };
    let era = if y_adj >= 0 { y_adj } else { y_adj - 399 } / 400;
    let yoe = y_adj - era * 400;
    let doy = (153 * (m + if m > 2 { -3 } else { 9 }) + 2) / 5 + d - 1;
    let doe = yoe * 365 + yoe / 4 - yoe / 100 + doy;
    let days = era * 146_097 + doe - 719_468;
    (days * 86_400 + hh * 3600 + mm * 60 + ss) as f64
}

fn read_http_head<R: BufRead>(reader: &mut R) -> Result<(u16, BTreeMap<String, String>), Error> {
    let mut status_line = String::new();
    reader.read_line(&mut status_line).map_err(|e| {
        store_err("farm.s3_io", format!("failed reading HTTP status: {e}"), "retry")
    })?;
    let status: u16 = status_line
        .split_whitespace()
        .nth(1)
        .and_then(|s| s.parse().ok())
        .ok_or_else(|| store_err("farm.s3_io", format!("malformed HTTP status: {status_line:?}"), "retry"))?;
    let mut headers = BTreeMap::new();
    loop {
        let mut line = String::new();
        let n = reader.read_line(&mut line).map_err(|e| {
            store_err("farm.s3_io", format!("failed reading HTTP header: {e}"), "retry")
        })?;
        if n == 0 || line == "\r\n" || line == "\n" {
            break;
        }
        if let Some((k, v)) = line.split_once(':') {
            headers.insert(k.trim().to_ascii_lowercase(), v.trim().to_owned());
        }
    }
    Ok((status, headers))
}

fn stream_http_body<R: BufRead, W: Write>(
    reader: &mut R,
    headers: &BTreeMap<String, String>,
    out: &mut W,
) -> Result<(), Error> {
    let chunked = headers
        .get("transfer-encoding")
        .is_some_and(|v| v.to_ascii_lowercase().contains("chunked"));
    if chunked {
        loop {
            let mut size_line = String::new();
            reader.read_line(&mut size_line).map_err(|e| {
                store_err("farm.s3_io", format!("chunk size read failed: {e}"), "retry")
            })?;
            let hex_part = size_line.trim().split(';').next().unwrap_or("0");
            let len = usize::from_str_radix(hex_part, 16).unwrap_or(0);
            if len == 0 {
                let mut trailer = String::new();
                let _ = reader.read_line(&mut trailer);
                break;
            }
            let mut remaining = len;
            let mut buf = vec![0u8; remaining.min(256 * 1024)];
            while remaining > 0 {
                let want = remaining.min(buf.len());
                reader.read_exact(&mut buf[..want]).map_err(|e| {
                    store_err("farm.s3_io", format!("chunk body read failed: {e}"), "retry")
                })?;
                out.write_all(&buf[..want]).map_err(|e| {
                    store_err("farm.store_io", format!("write failed: {e}"), "check disk")
                })?;
                remaining -= want;
            }
            let mut crlf = [0u8; 2];
            let _ = reader.read_exact(&mut crlf);
        }
        return Ok(());
    }
    if let Some(len) = headers.get("content-length").and_then(|s| s.parse::<u64>().ok()) {
        let mut remaining = len;
        let mut buf = vec![0u8; 256 * 1024];
        while remaining > 0 {
            let want = (remaining as usize).min(buf.len());
            let n = reader.read(&mut buf[..want]).map_err(|e| {
                store_err("farm.s3_io", format!("body read failed: {e}"), "retry")
            })?;
            if n == 0 {
                return Err(store_err("farm.s3_io", "unexpected EOF in HTTP body", "retry"));
            }
            out.write_all(&buf[..n]).map_err(|e| {
                store_err("farm.store_io", format!("write failed: {e}"), "check disk")
            })?;
            remaining -= n as u64;
        }
        return Ok(());
    }
    let mut buf = vec![0u8; 64 * 1024];
    loop {
        let n = reader.read(&mut buf).map_err(|e| {
            store_err("farm.s3_io", format!("body read failed: {e}"), "retry")
        })?;
        if n == 0 {
            break;
        }
        out.write_all(&buf[..n]).map_err(|e| {
            store_err("farm.store_io", format!("write failed: {e}"), "check disk")
        })?;
    }
    Ok(())
}

fn read_http_body<R: BufRead>(reader: &mut R, headers: &BTreeMap<String, String>) -> Result<Vec<u8>, Error> {
    let mut out = Vec::new();
    stream_http_body(reader, headers, &mut out)?;
    Ok(out)
}

fn xml_unescape(s: &str) -> String {
    s.replace("&amp;", "&")
        .replace("&lt;", "<")
        .replace("&gt;", ">")
        .replace("&quot;", "\"")
        .replace("&apos;", "'")
}

fn xml_tag<'a>(haystack: &'a str, tag: &str) -> Option<&'a str> {
    let open = format!("<{tag}>");
    let close = format!("</{tag}>");
    let a = haystack.find(&open)? + open.len();
    let b = haystack[a..].find(&close)? + a;
    Some(&haystack[a..b])
}

pub fn parse_list_v2_xml(xml: &str, strip_prefix: &str) -> (Vec<StoreObject>, Option<String>) {
    let mut out = Vec::new();
    let mut rest = xml;
    while let Some(start) = rest.find("<Contents>") {
        let after = &rest[start + "<Contents>".len()..];
        let Some(end) = after.find("</Contents>") else { break };
        let chunk = &after[..end];
        if let Some(raw_key) = xml_tag(chunk, "Key") {
            let unesc = xml_unescape(raw_key);
            let rel = unesc.strip_prefix(strip_prefix).unwrap_or(&unesc).to_owned();
            let size = xml_tag(chunk, "Size")
                .and_then(|s| s.parse::<u64>().ok())
                .unwrap_or(0);
            let lm = xml_tag(chunk, "LastModified")
                .map(unix_from_iso8601)
                .unwrap_or(0.0);
            out.push(StoreObject {
                key: rel,
                size,
                last_modified_s: lm,
            });
        }
        rest = &after[end + "</Contents>".len()..];
    }
    let next_tok = xml_tag(xml, "NextContinuationToken").map(xml_unescape);
    (out, next_tok)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn hmac_sha256_matches_rfc4231_vector_1() {
        let key = [0x0bu8; 20];
        let data = b"Hi There";
        let got = hex_lower(&hmac_sha256(&key, data));
        assert_eq!(got, "b0344c61d8db38535ca8afceaf0bf12b881dc200c9833da726e9376c2e32cff7");
    }

    #[test]
    fn dir_store_roundtrip_and_prefix_list() {
        let td = tempfile::tempdir().unwrap();
        let st = DirStore::open(td.path()).unwrap();
        st.put_bytes("state/a.json", b"{\"ok\":true}").unwrap();
        st.put_bytes("jobs/a/1.json", b"{}").unwrap();
        assert_eq!(st.head_size("state/a.json").unwrap(), Some(11));
        assert_eq!(st.get_bytes("state/a.json").unwrap().unwrap(), b"{\"ok\":true}");
        let listed = st.list_prefix("state/").unwrap();
        assert_eq!(listed.len(), 1);
        assert_eq!(listed[0].key, "state/a.json");
        st.delete("state/a.json").unwrap();
        assert_eq!(st.get_bytes("state/a.json").unwrap(), None);
    }

    #[test]
    fn parse_list_v2_extracts_objects_and_token() {
        let xml = r#"<ListBucketResult><Contents><Key>farm/state/a.json</Key><LastModified>2026-12-28T15:00:00.000Z</LastModified><Size>42</Size></Contents><NextContinuationToken>tok&amp;1</NextContinuationToken></ListBucketResult>"#;
        let (items, tok) = parse_list_v2_xml(xml, "farm/");
        assert_eq!(items.len(), 1);
        assert_eq!(items[0].key, "state/a.json");
        assert_eq!(items[0].size, 42);
        assert_eq!(tok.as_deref(), Some("tok&1"));
    }
}
