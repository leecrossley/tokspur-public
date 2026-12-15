//! One worker owns the GPU. An admitted agent retains its place in the
//! memory budget while it runs, including the instant it yields the worker.
use std::collections::VecDeque;

pub(crate) struct AgentQueue<T> {
    ready: VecDeque<T>,
    agents: usize,
    running: usize,
}

impl<T> std::fmt::Debug for AgentQueue<T> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("AgentQueue")
            .field("queued", &self.ready.len())
            .field("running", &self.running)
            .finish_non_exhaustive()
    }
}

impl<T> AgentQueue<T> {
    pub(crate) fn new(agents: usize) -> Self {
        Self {
            ready: VecDeque::new(),
            agents,
            running: 0,
        }
    }

    pub(crate) fn waiting(&self) -> usize {
        self.agents.saturating_sub(1).max(1)
    }

    pub(crate) fn is_empty(&self) -> bool {
        self.ready.is_empty()
    }

    #[cfg(test)]
    pub(crate) fn is_idle(&self) -> bool {
        self.ready.is_empty() && self.running == 0
    }

    pub(crate) fn cooperative(&self) -> bool {
        self.agents > 1
    }

    pub(crate) fn is_full(&self) -> bool {
        if self.cooperative() {
            self.ready.len() + self.running >= self.agents
        } else {
            // Preserve the original single waiting slot in ordinary serving.
            !self.is_empty()
        }
    }

    pub(crate) fn admit(&mut self, job: T) {
        debug_assert!(!self.is_full());
        self.ready.push_back(job);
    }

    pub(crate) fn take(&mut self) -> Option<T> {
        debug_assert_eq!(self.running, 0);
        let job = self.ready.pop_front();
        self.running = usize::from(job.is_some());
        job
    }

    pub(crate) fn front(&self) -> Option<&T> {
        self.ready.front()
    }

    // A wave still consumes its slots while the worker owns the jobs.
    pub(crate) fn take_peers(&mut self, eligible: impl Fn(&T) -> bool) -> Vec<T> {
        debug_assert_eq!(self.running, 1);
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
            self.admit(job);
        }
    }

    pub(crate) fn drain(&mut self) {
        self.ready.clear();
    }
}
