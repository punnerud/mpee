//! [`Big<T>`]: a vector that, while [`beside`] a map is in force, moves to a
//! file once it is large. What isn't in use can then leave memory, so that
//! joining maps takes less of it than the joined map is large.

use crate::buffer::Buffer;
use std::ops::{Deref, DerefMut};

/// Plain numbers, or tuples of them: any bytes are a value.
///
/// # Safety
/// The type must hold no references, padding or forbidden bit patterns.
pub unsafe trait Plain: Copy {}
unsafe impl Plain for u8 {}
unsafe impl Plain for u32 {}
unsafe impl Plain for i64 {}
unsafe impl Plain for f32 {}
unsafe impl Plain for (u32, u32) {}
unsafe impl Plain for (i32, i32) {}
unsafe impl Plain for (f32, f32) {}
unsafe impl Plain for (i64, u32, u32) {}

pub struct Big<T: Plain>(Kind<T>);

enum Kind<T> {
    Memory(Vec<T>),
    #[cfg(all(feature = "native", unix))]
    File { file: std::fs::File, map: memmap2::MmapMut, len: usize, of: std::marker::PhantomData<T> },
}

#[cfg(all(feature = "native", unix))]
mod place {
    use std::cell::RefCell;
    use std::path::PathBuf;

    /// From this many bytes on a vector goes to a file.
    pub const LARGE: usize = if cfg!(test) { 64 } else { 16 << 20 };

    thread_local!(pub static BESIDE: RefCell<Option<PathBuf>> = const { RefCell::new(None) });

    /// A file without a name: gone when it is closed, however that comes.
    pub fn file(bytes: usize) -> Option<(std::fs::File, memmap2::MmapMut)> {
        static COUNT: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
        let mut path = BESIDE.with_borrow(|b| b.clone())?.into_os_string();
        let nr = COUNT.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        path.push(format!(".tmp-{}-{nr}", std::process::id()));
        let file = std::fs::OpenOptions::new().read(true).write(true).create_new(true).open(&path).ok()?;
        std::fs::remove_file(&path).ok()?;
        file.set_len(bytes as u64).ok()?;
        // Safety: nobody else can open it.
        let map = unsafe { memmap2::MmapMut::map_mut(&file) }.ok()?;
        Some((file, map))
    }
}

/// Until dropped, large vectors made on this thread go next to `map`.
#[must_use]
pub struct Beside(());

/// `takes`: how many bytes the work would take in memory. It is done there if
/// that is less than half of what the machine has, which is faster; or if files
/// can't be used like this, or the disk hasn't room for them and the result.
pub fn beside(map: &str, takes: u64) -> Beside {
    #[cfg(all(feature = "native", unix))]
    if takes >= memory() / 2 && free(map).is_some_and(|free| free / 5 >= takes / 2) {
        place::BESIDE.set(Some(map.into()));
    }
    let _ = (map, takes);
    Beside(())
}

impl Drop for Beside {
    fn drop(&mut self) {
        #[cfg(all(feature = "native", unix))]
        place::BESIDE.set(None);
    }
}

#[cfg(all(feature = "native", unix))]
fn free(map: &str) -> Option<u64> {
    use std::os::unix::ffi::OsStrExt;
    let dir = std::path::Path::new(map).parent().filter(|d| !d.as_os_str().is_empty());
    let dir = std::ffi::CString::new(dir.map_or(&b"."[..], |d| d.as_os_str().as_bytes())).ok()?;
    let mut s: libc::statvfs = unsafe { std::mem::zeroed() };
    // Safety: a valid path and a struct to fill.
    #[allow(clippy::unnecessary_cast)] // of other widths elsewhere
    (unsafe { libc::statvfs(dir.as_ptr(), &mut s) } == 0).then(|| s.f_bavail as u64 * s.f_frsize as u64)
}

/// Of the machine; `MPEE_MEMORY_MB` for less.
#[cfg(all(feature = "native", unix))]
fn memory() -> u64 {
    if let Some(mb) = std::env::var("MPEE_MEMORY_MB").ok().and_then(|v| v.parse::<u64>().ok()) {
        return mb << 20;
    }
    // Safety: only asks.
    let (pages, size) = unsafe { (libc::sysconf(libc::_SC_PHYS_PAGES), libc::sysconf(libc::_SC_PAGESIZE)) };
    if pages > 0 && size > 0 { pages as u64 * size as u64 } else { u64::MAX }
}

impl<T: Plain> Big<T> {
    pub fn new() -> Self {
        Big(Kind::Memory(Vec::new()))
    }

    pub fn filled(value: T, n: usize) -> Self {
        #[cfg(all(feature = "native", unix))]
        if n * size_of::<T>() >= place::LARGE {
            if let Some((file, map)) = place::file(n * size_of::<T>()) {
                let mut new = Big(Kind::File { file, map, len: n, of: std::marker::PhantomData });
                new.fill(value);
                return new;
            }
        }
        Big(Kind::Memory(vec![value; n]))
    }

    pub fn copy(of: &[T]) -> Self {
        let Some(&first) = of.first() else { return Big::new() };
        let mut new = Big::filled(first, of.len());
        new.copy_from_slice(of);
        new
    }

    #[inline]
    pub fn push(&mut self, value: T) {
        match &mut self.0 {
            Kind::Memory(v) if v.len() < v.capacity() => v.push(value),
            #[cfg(all(feature = "native", unix))]
            Kind::File { map, len, .. } if (*len + 1) * size_of::<T>() <= map.len() => {
                // Safety: within the file, and a mapping starts at a page.
                unsafe { (map.as_mut_ptr() as *mut T).add(*len).write(value) };
                *len += 1;
            }
            _ => {
                self.grow();
                match &mut self.0 {
                    Kind::Memory(v) => v.push(value),
                    #[cfg(all(feature = "native", unix))]
                    Kind::File { .. } => self.push(value),
                }
            }
        }
    }

    /// Room for more, in a file from some size on.
    #[cold]
    fn grow(&mut self) {
        #[cfg(all(feature = "native", unix))]
        match &mut self.0 {
            Kind::Memory(v) if v.len() * size_of::<T>() >= place::LARGE => {
                if let Some((file, map)) = place::file(2 * size_of_val(&v[..])) {
                    let old = std::mem::take(v);
                    self.0 = Kind::File { file, map, len: old.len(), of: std::marker::PhantomData };
                    self.copy_from_slice(&old);
                    return;
                }
            }
            Kind::File { file, map, .. } => {
                let bytes = 2 * map.len();
                file.set_len(bytes as u64).expect("room for a larger file");
                // Safety: as when it was made.
                *map = unsafe { memmap2::MmapMut::map_mut(&*file) }.expect("a larger mapping");
                return;
            }
            _ => {}
        }
        match &mut self.0 {
            Kind::Memory(v) => v.reserve(1),
            #[cfg(all(feature = "native", unix))]
            Kind::File { .. } => {}
        }
    }
}

impl<T: Plain> Default for Big<T> {
    fn default() -> Self {
        Big::new()
    }
}

impl<T: Plain> Deref for Big<T> {
    type Target = [T];
    #[inline]
    fn deref(&self) -> &[T] {
        match &self.0 {
            Kind::Memory(v) => v,
            // Safety: `len` have been written, and any bytes are a value.
            #[cfg(all(feature = "native", unix))]
            Kind::File { map, len, .. } => unsafe { std::slice::from_raw_parts(map.as_ptr() as *const T, *len) },
        }
    }
}

impl<T: Plain> DerefMut for Big<T> {
    #[inline]
    fn deref_mut(&mut self) -> &mut [T] {
        match &mut self.0 {
            Kind::Memory(v) => v,
            // Safety: as above.
            #[cfg(all(feature = "native", unix))]
            Kind::File { map, len, .. } => unsafe { std::slice::from_raw_parts_mut(map.as_mut_ptr() as *mut T, *len) },
        }
    }
}

impl<T: Plain> From<Vec<T>> for Big<T> {
    fn from(v: Vec<T>) -> Self {
        Big(Kind::Memory(v))
    }
}

impl<T: Plain> Extend<T> for Big<T> {
    fn extend<I: IntoIterator<Item = T>>(&mut self, items: I) {
        items.into_iter().for_each(|x| self.push(x));
    }
}

impl<T: Plain> FromIterator<T> for Big<T> {
    fn from_iter<I: IntoIterator<Item = T>>(items: I) -> Self {
        let mut new = Big::new();
        new.extend(items);
        new
    }
}

impl<T: Plain> From<Big<T>> for Buffer<T> {
    fn from(v: Big<T>) -> Self {
        match v.0 {
            Kind::Memory(v) => v.into(),
            #[cfg(all(feature = "native", unix))]
            Kind::File { map, len, .. } => {
                Buffer::from_mmap(std::sync::Arc::new(map.make_read_only().expect("a mapping to read")), 0, len)
            }
        }
    }
}

#[cfg(all(test, feature = "native", unix))]
mod tests {
    use super::*;

    #[test]
    fn the_same_in_memory_and_in_a_file() {
        let name = std::env::temp_dir().join(format!("mpee-big-{}", std::process::id()));
        let name = name.to_str().unwrap();
        let all: Vec<u32> = (0..100_000).map(|x| x * 7).collect();
        for on_disk in [true, false] {
            let _here = on_disk.then(|| Beside(place::BESIDE.set(Some(name.into()))));
            let mut b: Big<u32> = all.iter().copied().collect();
            assert_eq!(matches!(b.0, Kind::File { .. }), on_disk);
            assert_eq!(b[..], all[..]);
            b.sort_unstable_by_key(|&x| std::cmp::Reverse(x));
            assert_eq!(b[0], all[99_999]);
            assert_eq!(Big::copy(&b)[..], b[..]);
            assert!(Big::filled(3u32, 1000).iter().all(|&x| x == 3));
            let b: Buffer<u32> = b.into();
            assert_eq!((b.len(), b[99_999]), (100_000, 0));
        }
        assert!(matches!(all.iter().copied().collect::<Big<u32>>().0, Kind::Memory(_)));
    }
}
