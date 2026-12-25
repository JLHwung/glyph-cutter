//! Work shared between threads.

use std::sync::atomic::{AtomicUsize, Ordering::Relaxed};
use std::sync::mpsc;

/// How many threads the machine runs at once.
pub fn cores() -> usize {
    std::thread::available_parallelism().map_or(1, usize::from)
}

/// The results of `work` for `0..count`, in order. Each worker has a thread, and takes the next item until
/// none is left.
pub fn share<W: Send, T: Send>(
    workers: &mut [W],
    count: usize,
    work: impl Fn(&mut W, usize) -> T + Sync,
) -> Vec<T> {
    if workers.len() == 1 || count == 1 {
        return (0..count).map(|at| work(&mut workers[0], at)).collect();
    }
    let next = AtomicUsize::new(0);
    let (sender, done) = mpsc::channel();
    std::thread::scope(|scope| {
        for worker in workers.iter_mut().take(count) {
            let (sender, next, work) = (sender.clone(), &next, &work);
            scope.spawn(move || {
                while let Some(at) = Some(next.fetch_add(1, Relaxed)).filter(|&at| at < count) {
                    sender.send((at, work(worker, at))).ok();
                }
            });
        }
    });
    drop(sender);
    let mut done: Vec<_> = done.into_iter().collect();
    done.sort_by_key(|(at, _)| *at);
    done.into_iter().map(|(_, result)| result).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn results_keep_their_order() {
        for workers in [1, 3, 200] {
            let squares = share(&mut vec![(); workers], 100, |(), at| at * at);
            assert_eq!(squares, (0..100).map(|at| at * at).collect::<Vec<_>>());
        }
        assert!(share(&mut [(), ()], 0, |(), at| at).is_empty());
    }
}
