//! A model's voices as files in its `voices` folder. The list is live: a voice added or
//! removed while the model serves is there, or gone, for the next stream.

use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::{Mutex, RwLock};
use std::time::SystemTime;

use crate::{Error, Result};

/// The extension of a voice file.
const EXTENSION: &str = "tinf";

/// A recording to make a voice from: a sound file as it was uploaded, and what is said in
/// it, for models that continue a transcript.
pub struct Recording {
    pub audio: Vec<u8>,
    pub text: Option<String>,
}

/// A file's size and time of change, which tell a file that is still being copied or was
/// replaced from one that is as it was.
pub(super) type Stamp = (u64, SystemTime);

pub(super) fn stamp(path: &Path) -> Result<Stamp> {
    let data = fs::metadata(path).map_err(|error| Error::Validation(format!("{}: {error}", path.display())))?;
    Ok((data.len(), data.modified().map_err(|error| Error::Validation(error.to_string()))?))
}

/// What a folder's files looked like, for telling what changed in it.
#[derive(Default)]
struct Stamps {
    /// Every voice file at the last look.
    seen: BTreeMap<String, Stamp>,
    /// The files that were listed, or passed over as no voices, as they were then.
    taken: BTreeMap<String, Stamp>,
    /// The listed voices whose files the last look did not find.
    missed: BTreeSet<String>,
}

pub struct VoiceFiles {
    folder: PathBuf,
    files: RwLock<BTreeMap<String, PathBuf>>,
    stamps: Mutex<Stamps>,
}

impl VoiceFiles {
    /// The voices in `folder`; a model without any cannot serve.
    pub fn scan(folder: &Path) -> Result<Self> {
        let voices = Self::listed(folder)?;
        if voices.names().is_empty() {
            return Err(Error::Validation(format!("{} contains no voices", folder.display())));
        }
        Ok(voices)
    }

    fn listed(folder: &Path) -> Result<Self> {
        let files = Self::read(folder)?;
        let seen = files.iter().map(|(name, path)| Ok((name.clone(), stamp(path)?))).collect::<Result<BTreeMap<_, _>>>()?;
        let stamps = Stamps { taken: seen.clone(), seen, missed: BTreeSet::new() };
        Ok(Self { folder: folder.to_owned(), files: RwLock::new(files), stamps: Mutex::new(stamps) })
    }

    /// What changed in the folder since its voices were listed. Files that are new or were
    /// replaced are returned once a second look finds them as the first did, as a file being
    /// copied grows between looks; one is not listed until `list` is called, or is passed
    /// over with `pass` when it is no voice. Voices whose files two looks in a row did not
    /// find are unlisted and their names returned: a folder on a network can be listed short
    /// for a moment, and a look that cannot read it at all changes nothing. The last voices
    /// listed are not unlisted.
    pub fn changes(&self) -> Result<(Vec<(String, PathBuf)>, Vec<String>)> {
        let found = Self::read(&self.folder)?;
        let now = found.iter().map(|(name, path)| Ok((name.clone(), stamp(path)?))).collect::<Result<BTreeMap<_, _>>>()?;
        let mut stamps = self.stamps.lock().expect("voice stamps lock poisoned");
        let mut files = self.files.write().expect("voice list lock poisoned");
        let settled = |(name, stamp): (&String, &Stamp)| stamps.seen.get(name) == Some(stamp) && stamps.taken.get(name) != Some(stamp);
        let fresh = now.iter().filter(|entry| settled(*entry)).map(|(name, _)| (name.clone(), found[name].clone())).collect::<Vec<_>>();
        let missing = files.keys().filter(|name| !found.contains_key(*name)).cloned().collect::<BTreeSet<_>>();
        let mut gone = missing.intersection(&stamps.missed).cloned().collect::<Vec<_>>();
        // A model always has a voice: its last ones stay listed, and served from what the
        // model holds of them, until another is listed beside them.
        if files.len() == gone.len() {
            gone.clear();
        }
        for name in &gone {
            files.remove(name);
            stamps.taken.remove(name);
        }
        stamps.missed = missing;
        stamps.seen = now;
        Ok((fresh, gone))
    }

    /// Passes over a file that is no voice, until it is replaced: one that `changes` returned,
    /// or one that is listed, which it is unlisted as.
    pub fn pass(&self, name: &str, path: &Path) -> Result<()> {
        self.stamps.lock().expect("voice stamps lock poisoned").taken.insert(name.to_owned(), stamp(path)?);
        self.files.write().expect("voice list lock poisoned").remove(name);
        Ok(())
    }

    fn read(folder: &Path) -> Result<BTreeMap<String, PathBuf>> {
        let mut files = BTreeMap::new();
        for entry in fs::read_dir(folder).map_err(|error| Error::Validation(format!("{}: {error}", folder.display())))? {
            let path = entry.map_err(|error| Error::Validation(error.to_string()))?.path();
            if path.extension().and_then(|extension| extension.to_str()) == Some(EXTENSION) {
                files.insert(path.file_stem().expect("a voice path has a stem").to_string_lossy().into_owned(), path);
            }
        }
        Ok(files)
    }

    pub fn names(&self) -> Vec<String> {
        self.files.read().expect("voice list lock poisoned").keys().cloned().collect()
    }

    pub fn all(&self) -> Vec<(String, PathBuf)> {
        self.files.read().expect("voice list lock poisoned").iter().map(|(name, path)| (name.clone(), path.clone())).collect()
    }

    pub fn path(&self, name: &str) -> Result<PathBuf> {
        self.files.read().expect("voice list lock poisoned").get(name).cloned().ok_or_else(|| Error::Catalog(format!("voice not found: {name}")))
    }

    /// Makes the file of a new voice `name` by running `tool` on the recording, and returns
    /// it; the voice is not listed until `list` is called. The tool is a command that takes
    /// `--audio FILE --output FILE` and `--text TEXT` when there is a transcript: it loads
    /// whatever encoder the model's voices need and is gone, with its memory, once the file
    /// is written.
    pub fn make(&self, name: &str, tool: &[String], recording: &Recording) -> Result<PathBuf> {
        if name.is_empty() || !name.chars().all(|character| character.is_ascii_alphanumeric() || matches!(character, '-' | '_')) {
            return Err(Error::Validation("a voice name is letters, digits, - and _".into()));
        }
        if self.files.read().expect("voice list lock poisoned").contains_key(name) {
            return Err(Error::Validation(format!("voice exists: {name}")));
        }
        let (program, arguments) = tool.split_first().ok_or_else(|| Error::Validation("the model has no voice_tool to make voices with".into()))?;
        let audio = self.folder.join(format!(".{name}.upload"));
        let output = self.folder.join(format!("{name}.{EXTENSION}"));
        fs::write(&audio, &recording.audio).map_err(|error| Error::Inference(error.to_string()))?;
        let mut command = Command::new(program);
        command.args(arguments).arg("--audio").arg(&audio).arg("--output").arg(&output);
        if let Some(text) = &recording.text {
            command.arg("--text").arg(text);
        }
        let ran = command.output();
        fs::remove_file(&audio).map_err(|error| Error::Inference(error.to_string()))?;
        let ran = ran.map_err(|error| Error::Inference(format!("voice tool {program}: {error}")))?;
        if !ran.status.success() {
            let said = String::from_utf8_lossy(&ran.stderr);
            return Err(Error::Validation(format!("voice tool failed: {}", said.lines().last().unwrap_or("no message"))));
        }
        Ok(output)
    }

    pub fn list(&self, name: &str, path: PathBuf) -> Result<()> {
        self.stamps.lock().expect("voice stamps lock poisoned").taken.insert(name.to_owned(), stamp(&path)?);
        self.files.write().expect("voice list lock poisoned").insert(name.to_owned(), path);
        Ok(())
    }

    /// Unlists a voice and deletes its file. The last voice of a model's own stays: a model
    /// serves at least one.
    pub fn remove(&self, name: &str) -> Result<()> {
        // Taken in the order `changes` takes them, which runs beside this.
        let mut stamps = self.stamps.lock().expect("voice stamps lock poisoned");
        let mut files = self.files.write().expect("voice list lock poisoned");
        if !files.contains_key(name) {
            return Err(Error::Catalog(format!("voice not found: {name}")));
        }
        if files.len() == 1 {
            return Err(Error::Validation("a model keeps at least one voice".into()));
        }
        let path = files.remove(name).expect("checked above");
        stamps.taken.remove(name);
        fs::remove_file(path).map_err(|error| Error::Inference(error.to_string()))
    }
}

#[cfg(test)]
mod tests {
    use std::fs;

    use super::{Recording, VoiceFiles};

    /// A tool that writes the recording as the voice file.
    fn copy() -> Vec<String> {
        ["sh", "-c", "cp \"$2\" \"$4\"", "tool"].map(String::from).to_vec()
    }

    fn folder(name: &str) -> std::path::PathBuf {
        let folder = std::env::temp_dir().join(format!("tinfer-voices-{name}-{}", std::process::id()));
        fs::create_dir_all(&folder).unwrap();
        fs::write(folder.join("first.tinf"), b"one").unwrap();
        folder
    }

    #[test]
    fn a_model_whose_only_voice_is_replaced_by_another_takes_the_other() {
        let folder = folder("swap");
        let voices = VoiceFiles::scan(&folder).unwrap();
        fs::remove_file(folder.join("first.tinf")).unwrap();
        let other = folder.join("other.tinf");
        fs::write(&other, b"other").unwrap();
        assert_eq!(voices.changes().unwrap(), (Vec::new(), Vec::new()));
        assert_eq!(voices.changes().unwrap(), (vec![("other".to_owned(), other.clone())], Vec::new()), "the only voice stays until the other is listed");
        voices.list("other", other).unwrap();
        assert_eq!(voices.changes().unwrap(), (Vec::new(), vec!["first".to_owned()]));
        assert_eq!(voices.names(), ["other"]);
        fs::remove_dir_all(folder).unwrap();
    }

    #[test]
    fn a_made_voice_is_a_file_the_tool_wrote_and_is_listed_when_told() {
        let folder = folder("make");
        let voices = VoiceFiles::scan(&folder).unwrap();
        let path = voices.make("second", &copy(), &Recording { audio: b"two".to_vec(), text: Some("said".into()) }).unwrap();
        assert_eq!(fs::read(&path).unwrap(), b"two");
        assert_eq!(voices.names(), ["first"]);
        voices.list("second", path).unwrap();
        assert_eq!(voices.names(), ["first", "second"]);
        assert!(!folder.join(".second.upload").exists(), "the upload is gone once the tool ran");
        fs::remove_dir_all(folder).unwrap();
    }

    #[test]
    fn a_voice_needs_a_plain_new_name_a_tool_and_a_tool_that_succeeds() {
        let folder = folder("refuse");
        let voices = VoiceFiles::scan(&folder).unwrap();
        let recording = Recording { audio: b"two".to_vec(), text: None };
        assert!(voices.make("../out", &copy(), &recording).is_err());
        assert!(voices.make("first", &copy(), &recording).is_err());
        assert!(voices.make("second", &[], &recording).is_err());
        assert!(voices.make("second", &["false".to_owned()], &recording).is_err());
        fs::remove_dir_all(folder).unwrap();
    }

    #[test]
    fn removing_deletes_the_file_and_the_last_voice_stays() {
        let folder = folder("remove");
        fs::write(folder.join("second.tinf"), b"two").unwrap();
        let voices = VoiceFiles::scan(&folder).unwrap();
        voices.remove("second").unwrap();
        assert!(!folder.join("second.tinf").exists());
        assert!(voices.remove("second").is_err());
        assert!(voices.remove("first").is_err());
        assert_eq!(voices.names(), ["first"]);
        fs::remove_dir_all(folder).unwrap();
    }

    #[test]
    fn a_file_put_in_the_folder_is_found_once_it_stopped_changing_and_one_deleted_is_unlisted() {
        let folder = folder("changes");
        let voices = VoiceFiles::scan(&folder).unwrap();
        assert_eq!(voices.changes().unwrap(), (Vec::new(), Vec::new()));

        let second = folder.join("second.tinf");
        fs::write(&second, b"tw").unwrap();
        assert_eq!(voices.changes().unwrap().0, Vec::new(), "it may still be growing");
        fs::write(&second, b"two, whole").unwrap();
        assert_eq!(voices.changes().unwrap().0, Vec::new(), "it grew since the look before");
        assert_eq!(voices.changes().unwrap().0, [("second".to_owned(), second.clone())]);
        voices.list("second", second.clone()).unwrap();
        assert_eq!(voices.changes().unwrap(), (Vec::new(), Vec::new()));

        fs::write(&second, b"replaced with another").unwrap();
        voices.changes().unwrap();
        assert_eq!(voices.changes().unwrap().0.len(), 1, "a replaced file is found again");
        voices.pass("second", &second).unwrap();
        assert_eq!(voices.changes().unwrap().0, Vec::new(), "a file passed over is left alone");
        assert_eq!(voices.names(), ["first"], "and is no voice of the model");

        fs::remove_file(&second).unwrap();
        assert_eq!(voices.changes().unwrap(), (Vec::new(), Vec::new()));
        fs::remove_file(folder.join("first.tinf")).unwrap();
        assert_eq!(voices.changes().unwrap(), (Vec::new(), Vec::new()), "one look that misses a file unlists nothing");
        assert_eq!(voices.changes().unwrap(), (Vec::new(), Vec::new()));
        assert_eq!(voices.names(), ["first"], "a model keeps its last voice");
        assert_eq!(voices.names(), ["first"]);
        fs::remove_dir_all(folder).unwrap();
    }
}
