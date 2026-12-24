//! Live prompt capabilities. Admission, slot assignment and this registry
//! share the queue lock. Native calls run outside it under the worker lease.
//! Revocation stops new admissions immediately. Only a matching GPU drain
//! acknowledgement or retirement of the whole worker frees a pinned slot.

use super::{LIVE_SLOTS, equal_secret};
use std::fmt;
use std::sync::Arc;
use std::time::{Duration, Instant};

const IDLE: Duration = Duration::from_secs(60);

#[derive(Debug, Clone, Copy, Eq, PartialEq)]
pub(super) enum Error {
    NotFound,
    Conflict,
    Capacity,
    Timeout,
    Unavailable,
}

impl Error {
    pub(super) fn status(self) -> i32 {
        match self {
            Self::NotFound => 404,
            Self::Conflict => 409,
            Self::Capacity => 429,
            Self::Timeout => 408,
            Self::Unavailable => 503,
        }
    }
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            Self::NotFound => "fork handle unavailable",
            Self::Conflict => "fork point unavailable",
            Self::Capacity => "fork capacity exhausted",
            Self::Timeout => "fork request deadline exceeded",
            Self::Unavailable => "fork worker unavailable",
        })
    }
}

impl std::error::Error for Error {}

/// Never include the client capability in telemetry or native commands.
#[derive(Clone)]
pub(super) struct Capability(String);

impl Capability {
    fn new() -> Self {
        let mut bytes = [0; 32];
        tokspur_sys::random_bytes(&mut bytes);
        Self(tokspur_text::sha256::hex(&bytes))
    }

    fn matches(&self, value: &str) -> bool {
        equal_secret(value.as_bytes(), self.0.as_bytes())
    }

    pub(super) fn as_str(&self) -> &str {
        &self.0
    }
}

impl fmt::Debug for Capability {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("Capability([redacted])")
    }
}

/// Internal identity. A delayed completion cannot release a newer root in
/// the same lane, including when the worker has been reset.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(super) struct Root {
    pub(super) slot: usize,
    pub(super) epoch: u64,
    pub(super) generation: u64,
}

/// Copy the ticket under the registry lock before contacting the worker.
/// The same parent may still be live when a timed-out seal finally returns.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
#[must_use = "take or cancel a latest reservation"]
pub(super) struct Ticket {
    pub(super) root: Root,
    sequence: u64,
}

#[derive(Debug)]
pub(super) struct Parent {
    pub(super) root: Root,
    pub(super) handle: Capability,
}

/// A linear admission, held from enqueue through completion or cancellation.
/// Move it into the job. Return it even if dispatch or client setup fails.
#[must_use = "finish an admitted child or roll back a rejected reservation"]
pub(super) struct Child {
    root: Root,
    point: Capability,
    prompt: Arc<[u32]>,
    latest: bool,
}

impl Child {
    pub(super) fn root(&self) -> Root {
        self.root
    }

    pub(super) fn capability(&self) -> Capability {
        self.point.clone()
    }

    pub(super) fn point(&self) -> &str {
        self.point.as_str()
    }

    pub(super) fn prompt(&self) -> &[u32] {
        &self.prompt
    }

    pub(super) fn latest(&self) -> bool {
        self.latest
    }
}

impl fmt::Debug for Child {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Child")
            .field("root", &self.root)
            .finish_non_exhaustive()
    }
}

/// Both selectors share one physical root. Only a point ID can admit
/// another reader of an answer snapshot while its first child is alive.
struct Point {
    id: Capability,
    ids: Arc<[u32]>,
    latest: bool,
    children: usize,
}

impl Point {
    fn admit(&mut self, root: Root) -> Child {
        self.children += 1;
        Child {
            root,
            point: self.id.clone(),
            prompt: Arc::clone(&self.ids),
            latest: self.latest,
        }
    }
}

enum ForkState {
    Free,
    Requested(Ticket),
    Sealed(Ticket, Option<Arc<[u32]>>),
    Active(Point),
}

struct Entry {
    root: Root,
    // Revocation drops the client capability, even with active users.
    handle: Option<Capability>,
    prompt: Option<Arc<[u32]>>,
    state: ForkState,
    sequence: u64,
    parent_active: bool,
    idle_since: Instant,
}

impl Entry {
    fn first_child(&mut self, ids: Arc<[u32]>, latest: bool) -> Child {
        let mut point = Point {
            id: Capability::new(),
            ids,
            latest,
            children: 0,
        };
        let child = point.admit(self.root);
        self.state = ForkState::Active(point);
        child
    }

    fn admits(&self, child: &Child) -> bool {
        self.root == child.root
            && matches!(&self.state, ForkState::Active(point) if point.id.matches(child.point()))
    }

    fn revoke(&mut self) {
        self.handle = None;
        // A waiting seal has no admitted child. Releasing a handle must
        // not revoke a child already transferred to the execution queue.
        if !matches!(self.state, ForkState::Active(_)) {
            self.state = ForkState::Free;
        }
    }

    fn requested(&self) -> Option<Ticket> {
        match self.state {
            ForkState::Requested(ticket) => Some(ticket),
            _ => None,
        }
    }

    fn idle(&self) -> bool {
        !self.parent_active && matches!(self.state, ForkState::Free)
    }

    fn retired(&self) -> bool {
        self.handle.is_none() && self.idle()
    }
}

pub(super) struct Registry {
    epoch: Option<u64>,
    generation: u64,
    slots: [Option<Entry>; LIVE_SLOTS],
}

impl fmt::Debug for Registry {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Registry")
            .field("pinned", &self.slots.iter().flatten().count())
            .finish_non_exhaustive()
    }
}

impl Registry {
    pub(super) fn new() -> Self {
        Self {
            epoch: Some(1),
            generation: 0,
            slots: std::array::from_fn(|_| None),
        }
    }

    fn find(&mut self, root: Root) -> Option<&mut Entry> {
        self.slots
            .get_mut(root.slot)?
            .as_mut()
            .filter(|e| e.root == root)
    }

    fn lookup(&mut self, handle: &str, now: Instant) -> Result<&mut Entry, Error> {
        self.expire(now);
        self.slots
            .iter_mut()
            .flatten()
            .find(|e| e.handle.as_ref().is_some_and(|cap| cap.matches(handle)))
            .ok_or(Error::NotFound)
    }

    /// Include revoked entries until the native owner acknowledges release.
    pub(super) fn pinned(&self, slot: usize) -> bool {
        self.slots.get(slot).is_some_and(Option::is_some)
    }

    /// Reserve under the same lock as claiming the parent's execution slot.
    /// When no free slot exists, drain expired/LRU releases before retrying.
    pub(super) fn reserve(&mut self, slot: usize, now: Instant) -> Result<Parent, Error> {
        self.expire(now);
        let target = self.slots.get_mut(slot).ok_or(Error::Capacity)?;
        if target.is_some() {
            return Err(Error::Capacity);
        }
        let root = Root {
            slot,
            epoch: self.epoch.ok_or(Error::Capacity)?,
            generation: self.generation.checked_add(1).ok_or(Error::Capacity)?,
        };
        let handle = Capability::new();
        self.generation = root.generation;
        *target = Some(Entry {
            root,
            handle: Some(handle.clone()),
            prompt: None,
            state: ForkState::Free,
            sequence: 0,
            parent_active: true,
            idle_since: now,
        });
        Ok(Parent { root, handle })
    }

    /// Publish the original committed IDs only after native capture. A client
    /// that released its handle early must not interrupt parent generation.
    pub(super) fn ready(&mut self, root: Root, prompt: Arc<[u32]>) -> Result<(), Error> {
        let entry = self.find(root).ok_or(Error::NotFound)?;
        if !entry.parent_active || entry.prompt.is_some() || prompt.is_empty() {
            return Err(Error::Conflict);
        }
        entry.prompt = Some(prompt);
        Ok(())
    }

    /// Pin through both the native round trip and the caller's wait. Neither
    /// a timed-out request nor a refused frontier refreshes the idle clock.
    pub(super) fn begin_latest(&mut self, handle: &str, now: Instant) -> Result<Ticket, Error> {
        let entry = self.lookup(handle, now)?;
        if entry.prompt.is_none() || !matches!(entry.state, ForkState::Free) {
            return Err(Error::Conflict);
        }
        entry.sequence = entry.sequence.checked_add(1).ok_or(Error::Capacity)?;
        let ticket = Ticket {
            root: entry.root,
            sequence: entry.sequence,
        };
        entry.state = ForkState::Requested(ticket);
        Ok(ticket)
    }

    pub(super) fn latest_needed(&self, root: Root) -> Option<Ticket> {
        self.slots
            .get(root.slot)?
            .as_ref()?
            .requested()
            .filter(|ticket| ticket.root == root)
    }

    pub(super) fn completed_request(&self, slot: usize) -> Option<Ticket> {
        let entry = self.slots.get(slot)?.as_ref()?;
        entry.requested().filter(|_| !entry.parent_active)
    }

    /// Publish once, only to the requester that initiated the native seal.
    /// The worker validates the header, UTF-8 and publication boundary. Check
    /// the retained prompt ancestry here before extending the capability.
    pub(super) fn sealed(&mut self, ticket: Ticket, ids: Option<Arc<[u32]>>) {
        if let Some(entry) = self.find(ticket.root)
            && entry.requested() == Some(ticket)
        {
            let valid = ids.filter(|ids| {
                entry
                    .prompt
                    .as_ref()
                    .is_some_and(|prompt| ids.len() > prompt.len() && ids.starts_with(prompt))
            });
            entry.state = ForkState::Sealed(ticket, valid);
        }
    }

    pub(super) fn take_latest(&mut self, ticket: Ticket) -> Result<Option<Child>, Error> {
        let entry = self.find(ticket.root).ok_or(Error::NotFound)?;
        match &entry.state {
            ForkState::Requested(t) if *t == ticket => Ok(None),
            ForkState::Sealed(t, ids) if *t == ticket => {
                let ids = ids.clone();
                entry.state = ForkState::Free;
                Ok(Some(entry.first_child(ids.ok_or(Error::Conflict)?, true)))
            }
            _ => Err(Error::NotFound),
        }
    }

    pub(super) fn cancel_latest(&mut self, ticket: Ticket) {
        if let Some(entry) = self.find(ticket.root)
            && matches!(entry.state, ForkState::Requested(t) | ForkState::Sealed(t, _) if t == ticket)
        {
            entry.state = ForkState::Free;
        }
    }

    /// Validate ancestry and capacity before pinning the point for admission.
    pub(super) fn candidate(
        &mut self,
        handle: &str,
        from: Option<&str>,
        now: Instant,
    ) -> Result<(Root, usize), Error> {
        let entry = self.lookup(handle, now)?;
        let prompt = entry.prompt.as_ref().ok_or(Error::Conflict)?;
        let wants_prompt = matches!(from, None | Some("prompt"));
        match &entry.state {
            ForkState::Free if wants_prompt => Ok((entry.root, prompt.len())),
            ForkState::Active(point)
                if (wants_prompt && !point.latest)
                    || from.is_some_and(|id| point.id.matches(id)) =>
            {
                if point.children >= LIVE_SLOTS - 1 {
                    return Err(Error::Capacity);
                }
                Ok((entry.root, point.ids.len()))
            }
            _ => Err(Error::Conflict),
        }
    }

    /// Pin before waiting for capacity so another request cannot evict the
    /// parent between selection and enqueue. Roll back failed admissions.
    pub(super) fn fork(
        &mut self,
        handle: &str,
        from: Option<&str>,
        now: Instant,
    ) -> Result<Child, Error> {
        let (root, _) = self.candidate(handle, from, now)?;
        let entry = self.find(root).ok_or(Error::NotFound)?;
        if let ForkState::Active(point) = &mut entry.state {
            return Ok(point.admit(root));
        }
        let prompt = entry.prompt.clone().ok_or(Error::Conflict)?;
        Ok(entry.first_child(prompt, false))
    }

    pub(super) fn finish_parent(&mut self, root: Root, completed: bool, now: Instant) {
        if let Some(entry) = self.find(root)
            && entry.parent_active
        {
            entry.parent_active = false;
            if !completed || entry.prompt.is_none() {
                entry.revoke();
            }
            // An admission waiting for room may still be rejected. In that
            // case the last actual completion determines expiry and LRU.
            entry.idle_since = now;
        }
    }

    /// Check under the worker lease before attaching a queued child. Losing
    /// the worker invalidates the point, releasing the handle alone does not.
    pub(super) fn admitted(&self, child: &Child) -> bool {
        self.slots
            .get(child.root.slot)
            .and_then(Option::as_ref)
            .is_some_and(|entry| entry.admits(child))
    }

    pub(super) fn finish_child(&mut self, child: Child, now: Instant) {
        self.drop_child(child, Some(now));
    }

    /// A request refused before enqueue cannot refresh the handle or change
    /// the eviction order. Keep the time of any real completion during the wait.
    pub(super) fn reject_child(&mut self, child: Child) {
        self.drop_child(child, None);
    }

    fn drop_child(&mut self, child: Child, finished: Option<Instant>) {
        if let Some(entry) = self.find(child.root)
            && entry.admits(&child)
            && let ForkState::Active(point) = &mut entry.state
        {
            point.children -= 1;
            if point.children == 0 {
                entry.state = ForkState::Free;
            }
            if let Some(now) = finished {
                entry.idle_since = now;
            }
        }
    }

    pub(super) fn release(&mut self, handle: &str, now: Instant) -> Result<(), Error> {
        self.lookup(handle, now)?.revoke();
        Ok(())
    }

    pub(super) fn expire(&mut self, now: Instant) {
        for entry in self.slots.iter_mut().flatten() {
            if entry.idle() && now.saturating_duration_since(entry.idle_since) >= IDLE {
                entry.handle = None;
            }
        }
    }

    /// Called under capacity pressure. Drain earlier retirements before
    /// revoking another dormant handle. Never evict queued or active users.
    pub(super) fn evict_lru(&mut self, now: Instant, keep: Option<Root>) -> Option<Root> {
        self.expire(now);
        if let Some(root) = self.next_retired() {
            return Some(root);
        }
        let entry = self
            .slots
            .iter_mut()
            .flatten()
            .filter(|e| e.idle() && Some(e.root) != keep)
            .min_by_key(|e| e.idle_since)?;
        entry.handle = None;
        Some(entry.root)
    }

    /// Read under the single worker lease. Peeking repeatedly is harmless.
    /// The release ID stays pending until acknowledgement, even if the
    /// initiating client disconnects before the worker can issue a command.
    pub(super) fn next_retired(&self) -> Option<Root> {
        self.slots
            .iter()
            .flatten()
            .find(|e| e.retired())
            .map(|e| e.root)
    }

    /// Call only after the matching native release has drained on the GPU.
    pub(super) fn released(&mut self, root: Root) -> bool {
        if let Some(slot) = self.slots.get_mut(root.slot)
            && slot.as_ref().is_some_and(|e| e.root == root && e.retired())
        {
            *slot = None;
            return true;
        }
        false
    }

    /// The worker has lost all bindings. Do not send old releases into the
    /// new epoch, or let old finishes consume references in the new worker.
    pub(super) fn reset(&mut self) {
        self.slots.fill_with(|| None);
        self.epoch = self.epoch.and_then(|epoch| epoch.checked_add(1));
        self.generation = 0;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn at(start: Instant, seconds: u64) -> Instant {
        start + Duration::from_secs(seconds)
    }

    fn ready(store: &mut Registry, slot: usize, now: Instant) -> Parent {
        let p = store.reserve(slot, now).unwrap();
        store.ready(p.root, Arc::from([918_273, 440_662])).unwrap();
        p
    }

    fn answer() -> Arc<[u32]> {
        Arc::from([918_273, 440_662, 248_045, 11, 12, 13])
    }

    #[test]
    fn latest_and_prompt_take_turns_and_only_the_point_id_adds_answer_siblings() {
        let t = Instant::now();
        let mut r = Registry::new();
        let p = r.reserve(0, t).unwrap();
        let handle = p.handle.as_str();
        assert_eq!(r.begin_latest(handle, t), Err(Error::Conflict));
        r.ready(p.root, Arc::from([918_273, 440_662])).unwrap();
        let prompt = r.fork(handle, None, t).unwrap();
        assert!(!prompt.latest());
        assert_eq!(r.begin_latest(handle, t), Err(Error::Conflict));
        r.finish_child(prompt, t);
        let request = r.begin_latest(handle, t).unwrap();
        assert_eq!(request.root, p.root);
        assert_eq!(r.latest_needed(p.root), Some(request));
        assert_eq!(r.completed_request(p.root.slot), None);
        assert!(r.take_latest(request).unwrap().is_none());
        assert_eq!(r.begin_latest(handle, t), Err(Error::Conflict));
        assert_eq!(r.candidate(handle, None, t), Err(Error::Conflict));
        let ids = answer();
        r.sealed(request, Some(Arc::clone(&ids)));
        assert_eq!(r.latest_needed(p.root), None);
        assert_eq!(
            r.fork(handle, Some("prompt"), t).unwrap_err(),
            Error::Conflict
        );
        assert_eq!(r.begin_latest(handle, t), Err(Error::Conflict));
        let first = r.take_latest(request).unwrap().unwrap();
        let point = first.point().to_owned();
        assert_eq!(r.take_latest(request).unwrap_err(), Error::NotFound);
        r.cancel_latest(request);
        for selector in [None, Some("prompt"), Some("latest"), Some("bad")] {
            assert_eq!(r.fork(handle, selector, t).unwrap_err(), Error::Conflict);
        }
        assert_eq!(r.begin_latest(handle, t), Err(Error::Conflict));
        assert_eq!(
            r.candidate(handle, Some(&point), t),
            Ok((p.root, ids.len()))
        );
        let second = r.fork(handle, Some(&point), t).unwrap();
        r.finish_parent(p.root, true, t);
        let third = r.fork(handle, Some(&point), t).unwrap();
        for child in [&first, &second, &third] {
            assert!(child.latest() && r.admitted(child));
            assert_eq!(child.root(), p.root);
            assert!(child.point() == point && std::ptr::eq(child.prompt(), ids.as_ref()));
        }
        assert_eq!(
            r.fork(handle, Some(&point), t).unwrap_err(),
            Error::Capacity
        );
        assert_eq!(r.begin_latest(handle, t), Err(Error::Conflict));
        r.finish_child(first, t);
        r.reject_child(second);
        assert_eq!(r.candidate(handle, None, t), Err(Error::Conflict));
        r.finish_child(third, t);
        assert_eq!(Arc::strong_count(&ids), 1);
        assert_eq!(
            r.fork(handle, Some(&point), t).unwrap_err(),
            Error::Conflict
        );
        let original = r.fork(handle, Some("prompt"), t).unwrap();
        assert!(!original.latest() && original.prompt() == [918_273, 440_662]);
        r.finish_child(original, t);
        let next = r.begin_latest(handle, t).unwrap();
        assert_eq!(r.completed_request(p.root.slot), Some(next));
        let longer: Arc<[u32]> = Arc::from([918_273, 440_662, 248_045, 11, 12, 13, 14]);
        r.sealed(next, Some(Arc::clone(&longer)));
        let final_child = r.take_latest(next).unwrap().unwrap();
        assert!(final_child.latest() && final_child.point() != point);
        assert!(std::ptr::eq(final_child.prompt(), longer.as_ref()));
        r.finish_child(final_child, t);
    }

    #[test]
    fn delayed_seal_cannot_replace_a_newer_request_or_resurrect_a_lost_worker() {
        let t = Instant::now();
        let mut r = Registry::new();
        let p = ready(&mut r, 1, t);
        let handle = p.handle.as_str();
        let first = r.begin_latest(handle, t).unwrap();
        r.cancel_latest(first);
        let second = r.begin_latest(handle, t).unwrap();
        assert_ne!(first, second);
        r.sealed(first, Some(answer()));
        r.cancel_latest(first);
        assert_eq!(r.take_latest(first).unwrap_err(), Error::NotFound);
        assert!(r.take_latest(second).unwrap().is_none());
        r.finish_parent(p.root, true, t);
        assert_eq!(r.completed_request(1), Some(second));
        r.sealed(second, Some(answer()));
        assert_eq!(r.completed_request(1), None);
        r.reset();
        let new = ready(&mut r, 1, t);
        let request = r.begin_latest(new.handle.as_str(), t).unwrap();
        assert_ne!(p.root.epoch, new.root.epoch);
        assert_eq!(first.sequence, request.sequence);
        assert_eq!(r.take_latest(second).unwrap_err(), Error::NotFound);
        r.sealed(first, Some(answer()));
        r.cancel_latest(first);
        assert_eq!(r.latest_needed(p.root), None);
        assert_eq!(r.latest_needed(new.root), Some(request));
        r.sealed(request, Some(answer()));
        r.sealed(request, None);
        let user = r.take_latest(request).unwrap().unwrap();
        assert!(r.admitted(&user));
        r.reset();
        assert!(!r.admitted(&user));
        r.finish_child(user, t);
        assert!(!r.pinned(1));
    }

    #[test]
    fn malformed_or_unsafe_seals_refuse_once_without_extending_idle_time() {
        let t = Instant::now();
        for ids in [
            None,
            Some(Arc::from([])),
            Some(Arc::from([918_273, 440_662])),
            Some(Arc::from([918_273, 440_663, 248_045, 11])),
        ] {
            let mut r = Registry::new();
            let p = ready(&mut r, 0, t);
            r.finish_parent(p.root, true, t);
            let ticket = r.begin_latest(p.handle.as_str(), at(t, 59)).unwrap();
            r.sealed(ticket, ids);
            r.sealed(ticket, Some(answer()));
            assert_eq!(r.completed_request(0), None);
            assert_eq!(r.take_latest(ticket).unwrap_err(), Error::Conflict);
            assert_eq!(r.take_latest(ticket).unwrap_err(), Error::NotFound);
            r.expire(at(t, 60));
            assert_eq!(r.next_retired(), Some(p.root));
        }
    }

    #[test]
    fn discarded_seal_or_queue_admission_preserves_parent_completion_and_lru() {
        let t = Instant::now();
        for stage in 0..3 {
            let mut r = Registry::new();
            let p = ready(&mut r, 0, t);
            let ticket = r.begin_latest(p.handle.as_str(), t).unwrap();
            r.finish_parent(p.root, true, at(t, 10));
            if stage > 0 {
                r.sealed(ticket, Some(answer()));
            }
            let queued = (stage == 2).then(|| r.take_latest(ticket).unwrap().unwrap());
            let now = at(t, 90);
            assert!(r.evict_lru(now, None).is_none());
            assert!(!r.released(p.root));
            if let Some(queued) = queued {
                r.reject_child(queued);
            } else {
                r.cancel_latest(ticket);
            }
            r.expire(now);
            assert!(r.released(p.root));

            let older = ready(&mut r, 1, now);
            let newer = ready(&mut r, 2, now);
            r.finish_parent(older.root, true, now);
            r.finish_parent(newer.root, true, at(now, 3));
            let pending = r.begin_latest(older.handle.as_str(), at(now, 5)).unwrap();
            r.sealed(pending, Some(answer()));
            r.cancel_latest(pending);
            assert_eq!(r.evict_lru(at(now, 6), None), Some(older.root));
        }
    }

    #[test]
    fn release_and_cancellation_revoke_waiters_but_keep_admitted_latest_children() {
        let t = Instant::now();
        for release in [true, false] {
            for stage in 0..3 {
                let mut r = Registry::new();
                let p = ready(&mut r, 0, t);
                let ticket = r.begin_latest(p.handle.as_str(), t).unwrap();
                if stage > 0 {
                    r.sealed(ticket, Some(answer()));
                }
                let child = (stage == 2).then(|| r.take_latest(ticket).unwrap().unwrap());
                if release {
                    r.release(p.handle.as_str(), t).unwrap();
                }
                r.finish_parent(p.root, release, t);
                assert_eq!(r.latest_needed(p.root), None);
                assert_eq!(r.completed_request(0), None);
                assert_eq!(r.begin_latest(p.handle.as_str(), t), Err(Error::NotFound));
                r.sealed(ticket, Some(answer()));
                assert_eq!(r.take_latest(ticket).unwrap_err(), Error::NotFound);
                if let Some(child) = child {
                    assert!(r.admitted(&child));
                    assert!(!r.released(p.root));
                    r.finish_child(child, t);
                }
                assert_eq!(r.next_retired(), Some(p.root));
                assert!(r.released(p.root));
            }
        }
    }

    #[test]
    fn retains_only_the_captured_ids_and_one_live_prompt_point() {
        let now = Instant::now();
        let mut r = Registry::new();
        let p = r.reserve(0, now).unwrap();
        let handle = p.handle.as_str();
        assert_eq!(r.fork(handle, None, now).unwrap_err().status(), 409);
        assert_eq!(r.ready(p.root, Arc::from([])), Err(Error::Conflict));
        let ids: Arc<[u32]> = Arc::from([89, 41, 78]);
        r.ready(p.root, Arc::clone(&ids)).unwrap();
        assert_eq!(r.ready(p.root, Arc::from([99])), Err(Error::Conflict));
        let first = r.fork(handle, None, now).unwrap();
        let point = first.point().to_owned();
        let second = r.fork(handle, Some(&point), now).unwrap();
        let third = r.fork(handle, Some("prompt"), now).unwrap();
        for child in [&first, &second, &third] {
            assert_eq!(child.root(), p.root);
            assert!(child.point() == point);
            assert!(std::ptr::eq(child.prompt(), ids.as_ref()));
        }
        assert_eq!(r.fork(handle, None, now).unwrap_err().status(), 429);
        assert_eq!(
            r.fork(handle, Some("latest"), now).unwrap_err(),
            Error::Conflict
        );
        assert_eq!(r.fork(&point, None, now).unwrap_err().status(), 404);
        r.finish_child(second, now);
        r.finish_child(first, now);
        let sibling = r.fork(handle, Some(&point), now).unwrap();
        r.finish_child(third, now);
        r.finish_child(sibling, now);
        assert_eq!(
            r.fork(handle, Some(&point), now).unwrap_err(),
            Error::Conflict
        );
        assert_eq!(Arc::strong_count(&ids), 2);
        r.finish_parent(p.root, true, now);
        r.release(handle, now).unwrap();
        assert_eq!(r.next_retired(), Some(p.root));
        assert!(r.released(p.root));
        assert_eq!(Arc::strong_count(&ids), 1);
    }

    #[test]
    fn active_or_queued_users_pause_the_idle_deadline() {
        let t = Instant::now();
        let mut r = Registry::new();
        let p = ready(&mut r, 1, t);
        let handle = p.handle.as_str();
        r.expire(at(t, 120));
        r.finish_parent(p.root, true, at(t, 121));
        let queued = r.fork(handle, None, at(t, 180)).unwrap();
        assert_eq!(r.evict_lru(at(t, 360), None), None);
        r.finish_child(queued, at(t, 361));
        r.expire(at(t, 420));
        assert_eq!(r.next_retired(), None);
        assert_eq!(
            r.fork(handle, None, at(t, 421)).unwrap_err(),
            Error::NotFound
        );
        assert_eq!(r.next_retired(), Some(p.root));
        assert!(r.released(p.root));
    }

    #[test]
    fn revoke_keeps_admitted_children_and_slot_until_drain() {
        for cancel in [false, true] {
            let now = Instant::now();
            let mut r = Registry::new();
            let parent = ready(&mut r, 2, now);
            let handle = parent.handle.as_str();
            let child = r.fork(handle, None, now).unwrap();
            if !cancel {
                r.release(handle, now).unwrap();
                assert_eq!(r.fork(handle, None, now).unwrap_err(), Error::NotFound);
                assert!(!r.released(parent.root));
            }
            r.finish_parent(parent.root, !cancel, now);
            assert!(r.admitted(&child));
            assert_eq!(r.fork(handle, None, now).unwrap_err(), Error::NotFound);
            assert_eq!(r.release(handle, now), Err(Error::NotFound));
            assert_eq!(r.evict_lru(now, None), None);
            assert_eq!(r.reserve(2, now).unwrap_err(), Error::Capacity);
            assert!(r.pinned(2));
            assert!(!r.released(parent.root));
            assert!(child.prompt() == [918_273, 440_662]);
            r.finish_child(child, now);
            assert_eq!(r.next_retired(), Some(parent.root));
            assert_eq!(r.next_retired(), Some(parent.root));
            assert_eq!(r.reserve(2, now).unwrap_err(), Error::Capacity);
            assert!(r.released(parent.root));
            assert!(!r.pinned(2));
            let replacement = ready(&mut r, 2, now);
            assert_ne!(replacement.root.generation, parent.root.generation);
            r.finish_parent(parent.root, false, now);
            r.finish_parent(replacement.root, false, now);
            assert!(!r.released(parent.root));
            assert_eq!(r.next_retired(), Some(replacement.root));
            assert!(r.released(replacement.root));
        }
    }

    #[test]
    fn expiry_precedes_lru_and_rejected_admissions_never_pin() {
        let t = Instant::now();
        let mut r = Registry::new();
        let active = ready(&mut r, 0, t);
        let newer = ready(&mut r, 1, t);
        let older = ready(&mut r, 2, t);
        let expired = ready(&mut r, 3, t);
        let in_queue = r.fork(active.handle.as_str(), None, t).unwrap();
        assert_eq!(r.reserve(LIVE_SLOTS, t).unwrap_err(), Error::Capacity);
        assert_eq!(r.evict_lru(t, None), None);
        r.finish_parent(expired.root, true, t);
        r.finish_parent(older.root, true, at(t, 10));
        r.finish_parent(newer.root, true, at(t, 20));
        assert_eq!(
            r.fork(older.handle.as_str(), Some("bad"), at(t, 25))
                .unwrap_err(),
            Error::Conflict
        );
        let now = at(t, 60);
        assert_eq!(r.evict_lru(now, None), Some(expired.root));
        assert_eq!(r.evict_lru(now, None), Some(expired.root));
        assert!(r.released(expired.root));
        assert_eq!(r.evict_lru(now, None), Some(older.root));
        assert!(r.released(older.root));
        assert_eq!(r.evict_lru(now, None), Some(newer.root));
        assert!(r.released(newer.root));
        assert_eq!(r.evict_lru(now, None), None);
        r.finish_child(in_queue, now);
        r.finish_parent(active.root, true, now);
        assert_eq!(r.evict_lru(now, None), Some(active.root));
        assert!(r.released(active.root));
        assert!(r.slots.iter().all(Option::is_none));
    }

    #[test]
    fn rejected_child_preserves_eviction_order_and_original_expiry() {
        let t = Instant::now();
        let mut r = Registry::new();
        let older = ready(&mut r, 0, t);
        let newer = ready(&mut r, 1, t);
        r.finish_parent(older.root, true, t);
        r.finish_parent(newer.root, true, at(t, 10));
        let reservation = r.fork(older.handle.as_str(), None, at(t, 59)).unwrap();
        let point = reservation.point().to_owned();
        r.reject_child(reservation);
        assert_eq!(
            r.fork(older.handle.as_str(), Some(&point), at(t, 59))
                .unwrap_err(),
            Error::Conflict
        );
        assert_eq!(r.evict_lru(at(t, 59), None), Some(older.root));
        assert!(r.released(older.root));
        let reservation = r.fork(newer.handle.as_str(), None, at(t, 69)).unwrap();
        r.expire(at(t, 70));
        assert!(r.next_retired().is_none());
        r.reject_child(reservation);
        r.expire(at(t, 70));
        assert_eq!(r.next_retired(), Some(newer.root));
    }

    #[test]
    fn rejected_reservation_keeps_concurrent_parent_or_sibling_completion_time() {
        for sibling in [false, true] {
            let t = Instant::now();
            let mut r = Registry::new();
            let p = ready(&mut r, 0, t);
            let handle = p.handle.as_str();
            let active = sibling.then(|| r.fork(handle, None, t).unwrap());
            if sibling {
                r.finish_parent(p.root, true, t);
            }
            let reservation = r.fork(handle, None, at(t, 58)).unwrap();
            if let Some(active) = active {
                r.finish_child(active, at(t, 59));
            } else {
                r.finish_parent(p.root, true, at(t, 59));
            }
            r.reject_child(reservation);
            r.expire(at(t, 118));
            assert!(r.next_retired().is_none());
            r.expire(at(t, 119));
            assert_eq!(r.next_retired(), Some(p.root));
        }
    }

    #[test]
    fn reset_isolates_reused_slots_and_stale_finishes() {
        let now = Instant::now();
        let mut r = Registry::new();
        let old = ready(&mut r, 0, now);
        let pending = r.fork(old.handle.as_str(), None, now).unwrap();
        let retired = ready(&mut r, 1, now);
        r.finish_parent(retired.root, false, now);
        r.reset();
        assert_eq!(r.next_retired(), None);
        assert_eq!(
            r.fork(old.handle.as_str(), None, now).unwrap_err(),
            Error::NotFound
        );
        let new = ready(&mut r, 0, now);
        assert_ne!(new.root.epoch, old.root.epoch);
        assert_eq!(new.root.generation, old.root.generation);
        assert_eq!(r.ready(old.root, Arc::from([9])), Err(Error::NotFound));
        let child = r.fork(new.handle.as_str(), None, now).unwrap();
        assert!(!r.admitted(&pending));
        assert!(r.admitted(&child));
        r.finish_parent(old.root, false, now);
        r.finish_child(pending, now);
        r.finish_parent(new.root, false, now);
        assert_eq!(r.next_retired(), None);
        r.finish_child(child, now);
        assert!(!r.released(retired.root));
        assert!(!r.released(old.root));
        assert!(r.released(new.root));
    }

    #[test]
    fn early_release_and_capture_failure_are_reclaimable() {
        let now = Instant::now();
        let mut r = Registry::new();
        let p = r.reserve(0, now).unwrap();
        r.release(p.handle.as_str(), now).unwrap();
        assert_eq!(r.next_retired(), None);
        r.ready(p.root, Arc::from([42])).unwrap();
        r.finish_parent(p.root, true, now);
        assert!(r.released(p.root));
        let p = r.reserve(0, now).unwrap();
        r.finish_parent(p.root, false, now);
        assert_eq!(
            r.fork(p.handle.as_str(), None, now).unwrap_err(),
            Error::NotFound
        );
        assert!(r.released(p.root));
    }

    #[test]
    fn debug_redacts_handles_points_and_prompt_ids() {
        let now = Instant::now();
        let mut r = Registry::new();
        let p = ready(&mut r, 0, now);
        let child = r.fork(p.handle.as_str(), None, now).unwrap();
        let debug = format!("{r:?} {p:?} {child:?}");
        assert!(!debug.contains("918273"));
        assert!(!debug.contains(child.point()));
        assert!(!debug.contains(p.handle.as_str()));
        assert!(p.handle.as_str() != child.point());
        assert_eq!(p.handle.as_str().len(), 64);
        r.finish_child(child, now);
    }
}
