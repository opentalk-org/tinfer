use crate::espeak::EspeakPhonemizer;
use crate::{AlignrustError, EngineConfig};
use libc::{c_int, pid_t};
use std::fs::File;
use std::io::{BufReader, BufWriter, Read, Write};
use std::os::fd::FromRawFd;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Mutex, MutexGuard};

pub trait Phonemizer: Send + Sync {
    /// Phonemes of each text, each phonemized on its own.
    fn texts_to_phonemes(&self, texts: &[String]) -> Result<Vec<String>, AlignrustError>;

    fn text_to_phonemes(&self, text: &str) -> Result<String, AlignrustError> {
        Ok(self.texts_to_phonemes(&[text.to_owned()])?.remove(0))
    }
}

impl Phonemizer for EspeakPhonemizer {
    fn texts_to_phonemes(&self, texts: &[String]) -> Result<Vec<String>, AlignrustError> {
        texts.iter().map(|text| EspeakPhonemizer::text_to_phonemes(self, text)).collect()
    }
}

struct WorkerIo {
    write: File,
    read: File,
}

struct Worker {
    pid: pid_t,
    io: Mutex<WorkerIo>,
}

pub struct ForkedEspeakPool {
    workers: Vec<Worker>,
    rr: AtomicUsize,
}

impl ForkedEspeakPool {
    pub fn new(cfg: &EngineConfig, workers: usize) -> Result<Self, AlignrustError> {
        if workers == 0 {
            return Err(AlignrustError::Message("workers must be > 0".to_owned()));
        }

        let mut out: Vec<Worker> = Vec::with_capacity(workers);
        for _ in 0..workers {
            out.push(spawn_worker(cfg)?);
        }
        // A worker loads its voice and dictionary on its first text; that happens here, all
        // workers at once, so no caller's text pays for it.
        std::thread::scope(|scope| {
            let warmed = out.iter().map(|worker| scope.spawn(|| exchange(&mut worker.io.lock().expect("fresh worker io"), &["warm up.".to_owned()]))).collect::<Vec<_>>();
            warmed.into_iter().try_for_each(|warm| warm.join().expect("warming a worker does not panic").map(drop))
        })?;

        Ok(Self { workers: out, rr: AtomicUsize::new(0) })
    }

    fn acquire(&self) -> Result<MutexGuard<'_, WorkerIo>, AlignrustError> {
        let start = self.rr.fetch_add(1, Ordering::Relaxed) % self.workers.len();
        for k in 0..self.workers.len() {
            let idx = (start + k) % self.workers.len();
            if let Ok(g) = self.workers[idx].io.try_lock() {
                return Ok(g);
            }
        }
        self.workers[start].io.lock().map_err(|_| AlignrustError::Message("worker io mutex poisoned".to_owned()))
    }
}

impl Phonemizer for ForkedEspeakPool {
    /// All texts go to one worker in one round trip: alignment asks for many short texts at
    /// once, and a round trip per text would cost more than phonemizing it.
    fn texts_to_phonemes(&self, texts: &[String]) -> Result<Vec<String>, AlignrustError> {
        exchange(&mut *self.acquire()?, texts)
    }
}

/// Writes a count, then each text as length and bytes.
fn write_texts(write: impl Write, texts: &[String]) -> std::io::Result<()> {
    let mut write = BufWriter::new(write);
    write.write_all(&(texts.len() as u32).to_le_bytes())?;
    for text in texts {
        write.write_all(&(text.len() as u32).to_le_bytes())?;
        write.write_all(text.as_bytes())?;
    }
    write.flush()
}

/// Reads what `write_texts` wrote.
fn read_texts(mut read: impl Read) -> std::io::Result<Vec<String>> {
    let mut word = [0u8; 4];
    read.read_exact(&mut word)?;
    (0..u32::from_le_bytes(word))
        .map(|_| {
            read.read_exact(&mut word)?;
            let mut bytes = vec![0u8; u32::from_le_bytes(word) as usize];
            read.read_exact(&mut bytes)?;
            String::from_utf8(bytes).map_err(|_| std::io::Error::new(std::io::ErrorKind::InvalidData, "text is not UTF-8"))
        })
        .collect()
}

/// Sends `texts` to a worker and reads their phonemes back.
fn exchange(io: &mut WorkerIo, texts: &[String]) -> Result<Vec<String>, AlignrustError> {
    write_texts(&mut io.write, texts).map_err(|e| AlignrustError::Message(format!("worker write failed: {e}")))?;
    let phonemes = read_texts(BufReader::new(&mut io.read)).map_err(|e| AlignrustError::Message(format!("worker read failed: {e}")))?;
    assert_eq!(phonemes.len(), texts.len(), "a worker answers every text");
    Ok(phonemes)
}

impl Drop for ForkedEspeakPool {
    fn drop(&mut self) {
        for w in &self.workers {
            let _ = unsafe { libc::kill(w.pid, libc::SIGTERM) };
        }
        for w in &self.workers {
            let mut status: c_int = 0;
            unsafe {
                libc::waitpid(w.pid, &mut status as *mut c_int, 0);
            }
        }
    }
}

fn spawn_worker(cfg: &EngineConfig) -> Result<Worker, AlignrustError> {
    let mut p2c = [0; 2];
    let mut c2p = [0; 2];

    let ok1 = unsafe { libc::pipe(p2c.as_mut_ptr()) };
    if ok1 != 0 {
        return Err(AlignrustError::Message("pipe failed".to_owned()));
    }
    let ok2 = unsafe { libc::pipe(c2p.as_mut_ptr()) };
    if ok2 != 0 {
        unsafe {
            libc::close(p2c[0]);
            libc::close(p2c[1]);
        }
        return Err(AlignrustError::Message("pipe failed".to_owned()));
    }

    let pid = unsafe { libc::fork() };
    if pid < 0 {
        unsafe {
            libc::close(p2c[0]);
            libc::close(p2c[1]);
            libc::close(c2p[0]);
            libc::close(c2p[1]);
        }
        return Err(AlignrustError::Message("fork failed".to_owned()));
    }

    if pid == 0 {
        unsafe {
            libc::close(p2c[1]);
            libc::close(c2p[0]);
        }

        let phon = match EspeakPhonemizer::new(cfg) {
            Ok(v) => v,
            Err(_) => unsafe { libc::_exit(1) },
        };

        let mut r = BufReader::new(unsafe { File::from_raw_fd(p2c[0]) });
        let mut w = unsafe { File::from_raw_fd(c2p[1]) };
        while let Ok(texts) = read_texts(&mut r) {
            let phonemes = texts
                .iter()
                .map(|text| {
                    phon.text_to_phonemes(text).unwrap_or_else(|err| {
                        eprintln!("ERROR espeak_worker_phonemize_failed text={text:?} error={err}");
                        String::new()
                    })
                })
                .collect::<Vec<_>>();
            if write_texts(&mut w, &phonemes).is_err() {
                break;
            }
        }
        unsafe { libc::_exit(0) }
    }

    unsafe {
        libc::close(p2c[0]);
        libc::close(c2p[1]);
    }

    let write = unsafe { File::from_raw_fd(p2c[1]) };
    let read = unsafe { File::from_raw_fd(c2p[0]) };

    Ok(Worker { pid, io: Mutex::new(WorkerIo { write, read }) })
}
