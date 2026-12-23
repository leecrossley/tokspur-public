//! One worker owns the GPU. An admitted agent retains its place in the
//! memory budget while it runs, including the instant it yields the worker.
use std::collections::VecDeque;

#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub(crate) enum Priority {
    #[default]
    Foreground,
    Background,
}

pub(crate) const LIVE_SLOTS: usize = 4;

pub(crate) struct AgentQueue<T> {
    ready: VecDeque<T>,
    background: VecDeque<T>,
    agents: usize,
    running: usize,
    running_priority: Priority,
    // A private GPU slot stays assigned across every parser, SSE and
    // dispatch boundary. It never enters the legacy cooperative wave.
    live: [Option<Priority>; LIVE_SLOTS],
    // Completed parents retain a physical bank until the matching native
    // release has drained. Active parents already count as running jobs.
    pinned: [bool; LIVE_SLOTS],
}

impl<T> std::fmt::Debug for AgentQueue<T> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("AgentQueue")
            .field("queued", &(self.ready.len() + self.background.len()))
            .field("running", &self.in_flight())
            .finish_non_exhaustive()
    }
}

impl<T> AgentQueue<T> {
    pub(crate) fn new(agents: usize) -> Self {
        Self {
            ready: VecDeque::new(),
            background: VecDeque::new(),
            agents,
            running: 0,
            running_priority: Priority::Foreground,
            live: [None; LIVE_SLOTS],
            pinned: [false; LIVE_SLOTS],
        }
    }

    pub(crate) fn waiting(&self) -> usize {
        self.agents.saturating_sub(1).max(1)
    }

    pub(crate) fn is_empty(&self) -> bool {
        self.ready.is_empty() && self.background.is_empty()
    }

    #[cfg(test)]
    pub(crate) fn is_idle(&self) -> bool {
        self.is_empty() && self.in_flight() == 0
    }

    pub(crate) fn cooperative(&self) -> bool {
        self.agents > 1
    }

    fn in_flight(&self) -> usize {
        self.running + self.live.iter().flatten().count() + self.pinned_count()
    }

    fn pinned_count(&self) -> usize {
        self.pinned.iter().filter(|&&held| held).count()
    }

    pub(crate) fn is_full(&self) -> bool {
        if self.cooperative() {
            self.ready.len() + self.background.len() + self.in_flight() >= self.agents
        } else {
            // Preserve the original single waiting slot in ordinary serving.
            !self.is_empty()
        }
    }

    // The reserve limits the background population, including the job
    // currently owned by the worker. A foreground job may use the last slot.
    pub(crate) fn is_full_for(&self, priority: Priority) -> bool {
        self.is_full()
            || (priority == Priority::Background
                && self.background_count() + self.pinned_count() >= self.agents.saturating_sub(1))
    }

    fn background_count(&self) -> usize {
        self.background.len()
            + if self.running_priority == Priority::Background {
                self.running
            } else {
                0
            }
            + self
                .live
                .iter()
                .filter(|p| **p == Some(Priority::Background))
                .count()
    }

    pub(crate) fn reclaimable_for(&self, priority: Priority) -> bool {
        self.pinned_count() != 0
            && (priority == Priority::Foreground
                || self.background_count() < self.agents.saturating_sub(1))
    }

    // The worker lost all retained banks. Running jobs still own their
    // slots until their threads have dropped the session and HTTP state.
    pub(crate) fn clear_live_pins(&mut self) {
        self.pinned.fill(false);
    }

    pub(crate) fn failed_live_jobs(&mut self) -> Vec<T> {
        self.ready
            .drain(..)
            .chain(self.background.drain(..))
            .collect()
    }

    pub(crate) fn pin_completed(&mut self, slot: usize) {
        debug_assert!(self.live[slot].is_none() && !self.pinned[slot]);
        self.pinned[slot] = true;
    }

    pub(crate) fn unpin_completed(&mut self, slot: usize) {
        debug_assert!(self.live[slot].is_none() && self.pinned[slot]);
        self.pinned[slot] = false;
    }

    pub(crate) fn admit(&mut self, job: T) {
        debug_assert!(!self.is_full());
        self.ready.push_back(job);
    }

    pub(crate) fn admit_with_priority(&mut self, priority: Priority, job: T) {
        match priority {
            Priority::Foreground => self.admit(job),
            Priority::Background => {
                debug_assert!(!self.is_full_for(priority));
                self.background.push_back(job);
            }
        }
    }

    pub(crate) fn take(&mut self) -> Option<T> {
        debug_assert_eq!(self.in_flight(), 0);
        let job = if self.ready.is_empty() {
            self.running_priority = Priority::Background;
            self.background.pop_front()
        } else {
            self.running_priority = Priority::Foreground;
            self.ready.pop_front()
        };
        self.running = usize::from(job.is_some());
        job
    }

    // Stable slot assignment keeps a solo foreground on the same lane,
    // including when the first three background lanes are already busy.
    pub(crate) fn next_live_slot(&self) -> Option<usize> {
        debug_assert_eq!(self.agents, LIVE_SLOTS);
        debug_assert_eq!(self.running, 0);
        if !self.ready.is_empty() {
            (0..LIVE_SLOTS).find(|&i| self.live[i].is_none() && !self.pinned[i])
        } else if !self.background.is_empty() {
            (0..LIVE_SLOTS).rfind(|&i| self.live[i].is_none() && !self.pinned[i])
        } else {
            None
        }
    }

    pub(crate) fn take_live(&mut self, slot: usize) -> Option<T> {
        if self.next_live_slot() != Some(slot) {
            return None;
        }
        let (priority, job) = if let Some(job) = self.ready.pop_front() {
            (Priority::Foreground, job)
        } else {
            (Priority::Background, self.background.pop_front()?)
        };
        self.live[slot] = Some(priority);
        Some(job)
    }

    pub(crate) fn finish_live(&mut self, slot: usize) {
        debug_assert!(self.live[slot].is_some());
        self.live[slot] = None;
    }

    pub(crate) fn front(&self) -> Option<&T> {
        self.ready.front().or_else(|| self.background.front())
    }

    // A wave still consumes its slots while the worker owns the jobs.
    pub(crate) fn take_peers(&mut self, eligible: impl Fn(&T) -> bool) -> Vec<T> {
        debug_assert_eq!(self.running, 1);
        // Only legacy foreground jobs participate in waves.
        if self.running_priority == Priority::Background {
            return Vec::new();
        }
        let n = self.ready.iter().take_while(|job| eligible(job)).count();
        self.running += n;
        self.ready.drain(..n).collect()
    }

    pub(crate) fn restore_peers(&mut self, peers: Vec<T>) {
        debug_assert_eq!(self.running, peers.len() + 1);
        self.running = 1;
        for peer in peers.into_iter().rev() {
            self.ready.push_front(peer);
        }
    }

    pub(crate) fn finish(&mut self, continuation: Option<T>) {
        debug_assert!(self.running > 0);
        self.running -= 1;
        if let Some(job) = continuation {
            debug_assert!(self.cooperative());
            self.admit_with_priority(self.running_priority, job);
        }
    }

    pub(crate) fn drain(&mut self) {
        self.ready.clear();
        self.background.clear();
    }
}

#[cfg(test)]
mod tests {
    use super::{AgentQueue, Priority::*};

    #[test]
    fn failed_worker_returns_both_queues_for_refusal() {
        let mut q = AgentQueue::new(4);
        assert!(!q.reclaimable_for(Foreground));
        q.pin_completed(0);
        q.admit_with_priority(Background, 1);
        q.admit_with_priority(Background, 2);
        assert!(q.reclaimable_for(Background));
        q.admit(3);
        assert!(q.reclaimable_for(Foreground));
        assert_eq!(q.failed_live_jobs(), vec![3, 1, 2]);
        assert!(q.is_empty() && !q.is_idle());
        q.clear_live_pins();
        assert!(q.is_idle());
    }

    #[test]
    fn retained_parent_occupies_its_slot_and_preserves_the_foreground_reserve() {
        let mut q = AgentQueue::new(4);
        q.admit(10);
        assert_eq!(q.take_live(0), Some(10));
        q.finish_live(0);
        q.pin_completed(0);
        for i in 0..2 {
            assert!(!q.is_full_for(Background));
            q.admit_with_priority(Background, i);
            assert_eq!(q.take_live(3 - i), Some(i));
        }
        assert!(q.is_full_for(Background));
        assert!(!q.is_full_for(Foreground));
        q.admit(11);
        assert_eq!(q.next_live_slot(), Some(1));
        assert!(q.is_full());
        q.unpin_completed(0);
        assert_eq!(q.take_live(0), Some(11));
        for i in [0, 2, 3] {
            q.finish_live(i);
        }
        assert!(q.is_idle());
    }

    #[test]
    fn running_and_yielded_background_jobs_keep_their_slots() {
        let mut queue = AgentQueue::new(4);
        for job in 1..=3 {
            assert!(!queue.is_full_for(Background));
            queue.admit_with_priority(Background, job);
        }
        assert!(queue.is_full_for(Background));
        assert_eq!(queue.take(), Some(1));
        assert!(queue.is_full_for(Background));
        assert!(!queue.is_full_for(Foreground));
        queue.admit_with_priority(Foreground, 4);
        assert!(queue.is_full());
        assert!(queue.take_peers(|_| true).is_empty());
        queue.finish(Some(1));
        assert!(queue.is_full());
        assert_eq!(queue.front(), Some(&4));
        assert_eq!(queue.take(), Some(4));
        queue.finish(None);
        assert!(queue.is_full_for(Background));
        for job in [2, 3, 1] {
            assert_eq!(queue.take(), Some(job));
            queue.finish(None);
            assert!(!queue.is_full_for(Background));
        }
        assert!(queue.is_idle());
    }

    #[test]
    fn overlapping_foreground_turns_rotate_ahead_of_background_fifo() {
        let mut queue = AgentQueue::new(4);
        queue.admit_with_priority(Background, 1);
        queue.admit(2);
        assert_eq!(queue.take(), Some(2));
        queue.admit_with_priority(Background, 3);
        assert!(!queue.is_full_for(Background));
        queue.admit(4);
        queue.finish(Some(2));
        assert_eq!(queue.take(), Some(4));
        queue.finish(Some(4));
        assert_eq!(queue.take(), Some(2));
        queue.finish(None);
        assert_eq!(queue.take(), Some(4));
        assert!(queue.take_peers(|_| true).is_empty());
        queue.finish(None);
        assert_eq!(queue.take(), Some(1));
        queue.finish(None);
        assert_eq!(queue.front(), Some(&3));
        queue.drain();
        assert!(queue.is_idle());
    }

    #[test]
    fn live_slots_remain_charged_while_the_bound_session_yields() {
        let mut queue = AgentQueue::new(4);
        for slot in [3, 2, 1] {
            queue.admit_with_priority(Background, slot);
            assert_eq!(queue.take_live(0), None);
            assert_eq!(queue.take_live(slot), Some(slot));
        }
        assert!(queue.is_empty() && !queue.is_idle());
        assert!(queue.is_full_for(Background));
        assert!(!queue.is_full_for(Foreground));
        queue.admit(0);
        assert_eq!(queue.take_live(0), Some(0));
        assert!(queue.is_full());
        queue.finish_live(2);
        assert!(!queue.is_full_for(Background));
        queue.admit(5);
        assert_eq!(queue.take_live(2), Some(5));
        queue.drain();
        assert!(queue.is_full());
        for slot in 0..4 {
            queue.finish_live(slot);
        }
        assert!(queue.is_idle());
    }
}
