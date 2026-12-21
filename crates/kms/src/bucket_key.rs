// Copyright 2024 RustFS Team
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

//! Short-lived Vault bucket-key reuse, owned by the active KMS manager.

use crate::config::KmsBackend;
use crate::encryption::dek::DataKeyEnvelope;
use crate::error::{KmsError, Result};
use crate::service::{DataKey, ObjectEncryptionService, request_encryption_context};
use crate::types::{ObjectEncryptionContext, RewrapDataKeyResponse};
use moka::future::Cache;
use std::collections::BTreeMap;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, Weak};
use std::time::Duration;
use tokio::sync::{Mutex as AsyncMutex, OnceCell};
use tokio::time::Instant;

const BUCKET_KEY_TTL: Duration = Duration::from_secs(60);
const MAX_BUCKET_KEYS: u64 = 1024;
const MAX_WRAPS: u64 = 1 << 20;
const WRITE_IDLE: Duration = Duration::from_secs(10 * 60);
const WRITE_MAX_AGE: Duration = Duration::from_secs(30 * 60);
const ENV_WRITE_IDLE_REUSE: &str = "RUSTFS_KMS_BUCKET_KEY_IDLE_REUSE";

#[derive(Clone, Hash, PartialEq, Eq)]
struct Scope {
    generation: u64,
    key_id: String,
    requester: Option<String>,
    context: BTreeMap<String, String>,
}

struct BucketKey {
    data_key: DataKey,
    wrapped: Vec<u8>,
    wraps: AtomicU64,
}

impl BucketKey {
    fn reserve_nonce(&self) -> Option<[u8; 12]> {
        reserve_nonce(&self.wraps)
    }
}

fn reserve_nonce(wraps: &AtomicU64) -> Option<[u8; 12]> {
    let sequence = wraps
        .try_update(Ordering::Relaxed, Ordering::Relaxed, |n| (n < MAX_WRAPS).then(|| n + 1))
        .ok()?;
    let mut nonce = [0; 12];
    nonce[4..].copy_from_slice(&sequence.to_be_bytes());
    Some(nonce)
}

type WriteSlot = Arc<OnceCell<Result<BucketKey>>>;
type ReservedWriteKey = (DataKey, Vec<u8>, [u8; 12]);

/// A single write reservation. Record success only once the object key has been wrapped.
pub struct BucketKeyWrite {
    pub data_key: DataKey,
    pub wrapped: Vec<u8>,
    pub nonce: [u8; 12],
    candidate: Option<Arc<WriteCandidate>>,
}

impl BucketKeyWrite {
    pub fn mark_wrapped(&mut self) {
        if let Some(candidate) = self.candidate.take()
            && let Ok(mut last_wrap) = candidate.last_wrap.lock()
        {
            *last_wrap = Instant::now();
        }
    }
}

struct WriteCandidate {
    wrapped: Vec<u8>,
    created: Instant,
    last_wrap: Mutex<Instant>,
    wraps: AtomicU64,
}

impl WriteCandidate {
    fn new(wrapped: Vec<u8>, created: Instant) -> Self {
        Self {
            wrapped,
            created,
            last_wrap: Mutex::new(created),
            wraps: AtomicU64::new(0),
        }
    }

    fn eligible(&self, now: Instant) -> bool {
        self.wraps.load(Ordering::Relaxed) < MAX_WRAPS && self.within_time_limits(now)
    }

    fn within_time_limits(&self, now: Instant) -> bool {
        now.duration_since(self.created) < WRITE_MAX_AGE
            && self
                .last_wrap
                .lock()
                .is_ok_and(|last| now.saturating_duration_since(*last) < WRITE_IDLE)
    }
}

#[derive(Clone)]
struct OpenWriteKey {
    candidate: Arc<WriteCandidate>,
    data_key: DataKey,
    validated_at: Instant,
}

type CandidateSlot = Arc<AsyncMutex<Option<Arc<WriteCandidate>>>>;

struct IdleWrites {
    candidates: Cache<Scope, CandidateSlot>,
    opened: Cache<Scope, OpenWriteKey>,
}

impl IdleWrites {
    fn new() -> Self {
        Self {
            candidates: Cache::builder().max_capacity(MAX_BUCKET_KEYS).build(),
            opened: Cache::builder()
                .max_capacity(MAX_BUCKET_KEYS)
                .time_to_live(BUCKET_KEY_TTL)
                .build(),
        }
    }

    async fn reserve<F>(
        &self,
        scope: &Scope,
        generation: &AtomicU64,
        refresh: impl FnOnce(Option<Arc<WriteCandidate>>, Instant) -> F + Send,
    ) -> Result<BucketKeyWrite>
    where
        F: Future<Output = Result<(Arc<WriteCandidate>, DataKey)>> + Send,
    {
        let slot = self
            .candidates
            .get_with(scope.clone(), async { CandidateSlot::default() })
            .await;
        // Serialize refreshes per scope. The existing bounded Vault request policy
        // bounds the hold time; invalidation does not take this lock.
        let mut candidate = slot.lock().await;
        if scope.generation != generation.load(Ordering::Acquire) {
            return Err(KmsError::backend_error("SSE-KMS bucket key cache invalidated during write"));
        }
        let opened = self.opened.get(scope).await;
        let now = Instant::now();
        let (opened, refreshed) = match (candidate.as_ref(), opened) {
            (Some(current), Some(opened))
                if Arc::ptr_eq(current, &opened.candidate)
                    && now.duration_since(opened.validated_at) < BUCKET_KEY_TTL
                    && current.eligible(now) =>
            {
                (opened, false)
            }
            _ => {
                let previous = candidate.take().filter(|key| key.eligible(now));
                let (key, data_key) = refresh(previous, now).await?;
                (
                    OpenWriteKey {
                        candidate: key,
                        data_key,
                        validated_at: now,
                    },
                    true,
                )
            }
        };
        if !self
            .candidates
            .get(scope)
            .await
            .is_some_and(|active| Arc::ptr_eq(&active, &slot))
            || scope.generation != generation.load(Ordering::Acquire)
            || opened.validated_at.elapsed() >= BUCKET_KEY_TTL
            || !opened.candidate.eligible(Instant::now())
        {
            return Err(KmsError::backend_error("SSE-KMS bucket key write reservation expired"));
        }
        let nonce = reserve_nonce(&opened.candidate.wraps)
            .ok_or_else(|| KmsError::backend_error("SSE-KMS bucket key wrap budget exhausted"))?;
        if refreshed {
            self.opened.insert(scope.clone(), opened.clone()).await;
        }
        if !self
            .candidates
            .get(scope)
            .await
            .is_some_and(|active| Arc::ptr_eq(&active, &slot))
            || scope.generation != generation.load(Ordering::Acquire)
            || opened.validated_at.elapsed() >= BUCKET_KEY_TTL
            || !opened.candidate.within_time_limits(Instant::now())
        {
            return Err(KmsError::backend_error("SSE-KMS bucket key write reservation expired"));
        }
        *candidate = Some(opened.candidate.clone());
        Ok(BucketKeyWrite {
            data_key: opened.data_key,
            wrapped: opened.candidate.wrapped.clone(),
            nonce,
            candidate: Some(opened.candidate),
        })
    }
}

pub(crate) struct BucketKeyCache {
    writes: Cache<Scope, WriteSlot>,
    idle_writes: Option<IdleWrites>,
    reads: Cache<(Scope, Vec<u8>), DataKey>,
    generation: AtomicU64,
}

#[derive(Clone, Hash, PartialEq, Eq)]
struct RewrapScope {
    generation: u64,
    context: BTreeMap<String, String>,
    wrapped: Vec<u8>,
}

/// A bounded, short-lived memo for one bulk rekey sweep. Only wrapped keys
/// are stored, never a plaintext bucket or object key.
pub struct BucketKeyRewrapCache {
    owner: Weak<BucketKeyCache>,
    responses: Cache<RewrapScope, RewrapDataKeyResponse>,
}

impl Default for BucketKeyRewrapCache {
    fn default() -> Self {
        Self {
            owner: Weak::new(),
            responses: Cache::builder()
                .max_capacity(MAX_BUCKET_KEYS)
                .time_to_live(BUCKET_KEY_TTL)
                .build(),
        }
    }
}

impl BucketKeyCache {
    pub(crate) fn new() -> Self {
        Self::with_idle_reuse(rustfs_utils::get_env_bool(ENV_WRITE_IDLE_REUSE, false))
    }

    pub(crate) fn with_idle_reuse(enabled: bool) -> Self {
        Self {
            writes: Cache::builder()
                .max_capacity(MAX_BUCKET_KEYS)
                .time_to_live(BUCKET_KEY_TTL)
                .build(),
            idle_writes: enabled.then(IdleWrites::new),
            reads: Cache::builder()
                .max_capacity(MAX_BUCKET_KEYS)
                .time_to_live(BUCKET_KEY_TTL)
                .build(),
            generation: AtomicU64::new(0),
        }
    }

    #[cfg(all(test, feature = "vault"))]
    pub(crate) fn drop_open_idle_material(&self) {
        if let Some(idle) = &self.idle_writes {
            idle.opened.invalidate_all();
        }
    }

    pub(crate) fn invalidate(&self) {
        // A miss already fetching a key cannot publish to the new generation.
        self.generation.fetch_add(1, Ordering::AcqRel);
        self.writes.invalidate_all();
        if let Some(idle) = &self.idle_writes {
            idle.candidates.invalidate_all();
            idle.opened.invalidate_all();
        }
        self.reads.invalidate_all();
    }

    fn scope(&self, key_id: &str, requester: Option<&str>, context: &ObjectEncryptionContext) -> Scope {
        Scope {
            generation: self.generation.load(Ordering::Acquire),
            key_id: key_id.to_owned(),
            requester: requester.map(str::to_owned),
            context: request_encryption_context(context).into_iter().collect(),
        }
    }

    async fn write_slot(&self, scope: &Scope, replace: impl FnMut(&WriteSlot) -> bool + Send) -> WriteSlot {
        self.writes
            .entry_by_ref(scope)
            .or_insert_with_if(async { Arc::new(OnceCell::new()) }, replace)
            .await
            .into_value()
    }

    async fn reserve_write_key<F>(&self, scope: &Scope, generate: impl Fn() -> F + Send + Sync) -> Result<ReservedWriteKey>
    where
        F: Future<Output = Result<BucketKey>> + Send,
    {
        if let Some(reservation) = self.try_reserve_write_key(scope, &generate).await? {
            return Ok(reservation);
        }

        let fresh_scope = Scope {
            generation: self.generation.load(Ordering::Acquire),
            ..scope.clone()
        };
        self.try_reserve_write_key(&fresh_scope, &generate)
            .await?
            .ok_or_else(|| KmsError::backend_error("SSE-KMS bucket key cache invalidated again during write"))
    }

    // Only a generation change while selecting or reserving a key returns
    // None. A failed Vault operation must not trigger a cache retry.
    async fn try_reserve_write_key<F>(
        &self,
        scope: &Scope,
        generate: &(impl Fn() -> F + Send + Sync),
    ) -> Result<Option<ReservedWriteKey>>
    where
        F: Future<Output = Result<BucketKey>> + Send,
    {
        // Slot selection is atomic; Vault I/O happens outside the cache operation.
        // Share a failed initialization with its waiters, but replace it on the next lookup.
        let mut slot = self.write_slot(scope, |slot| slot.get().is_some_and(Result::is_err)).await;
        for attempt in 0..2 {
            if scope.generation != self.generation.load(Ordering::Acquire) {
                return Ok(None);
            }
            let key = slot.get_or_init(generate).await.as_ref().map_err(Clone::clone)?;
            let nonce = key.reserve_nonce();
            if scope.generation != self.generation.load(Ordering::Acquire) {
                return Ok(None);
            }
            if let Some(nonce) = nonce {
                return Ok(Some((key.data_key.clone(), key.wrapped.clone(), nonce)));
            }
            if attempt == 0 {
                slot = self.write_slot(scope, |current| Arc::ptr_eq(current, &slot)).await;
            }
        }
        Err(KmsError::backend_error("SSE-KMS replacement bucket key wrap budget exhausted"))
    }
}

impl ObjectEncryptionService {
    /// Whether this service supports SSE-KMS Bucket Keys.
    pub fn supports_bucket_keys(&self) -> bool {
        self.kms_manager.backend_kind() == KmsBackend::VaultTransit.as_str()
    }

    /// Rewrap the shared bucket key once within this sweep's reuse window.
    /// Reuse is limited to the current manager, cache generation, exact
    /// wrapped key and encryption context. Failed requests are never cached.
    ///
    /// # Errors
    /// Returns the KMS rewrap error, or an error if the backend is unsuitable
    /// or the manager invalidates its bucket keys during the operation.
    pub async fn rewrap_bucket_key(
        &self,
        wrapped: &[u8],
        context: &ObjectEncryptionContext,
        cache: &mut BucketKeyRewrapCache,
    ) -> Result<RewrapDataKeyResponse> {
        if !self.supports_bucket_keys() {
            return Err(KmsError::invalid_operation("Bucket Keys require Vault Transit"));
        }
        let owner = self.kms_manager.bucket_keys();
        if !std::ptr::eq(cache.owner.as_ptr(), Arc::as_ptr(owner)) {
            cache.responses.invalidate_all();
            cache.owner = Arc::downgrade(owner);
        }
        let scope = RewrapScope {
            generation: owner.generation.load(Ordering::Acquire),
            context: request_encryption_context(context).into_iter().collect(),
            wrapped: wrapped.to_vec(),
        };
        let (response, fresh) = match cache.responses.get(&scope).await {
            Some(response) => (response, false),
            None => (self.rewrap_data_key(wrapped, context).await?, true),
        };
        if scope.generation != owner.generation.load(Ordering::Acquire) {
            return Err(KmsError::backend_error("SSE-KMS bucket key cache invalidated during rewrap"));
        }
        if fresh {
            cache.responses.insert(scope, response.clone()).await;
        }
        Ok(response)
    }

    /// Reuse a Vault-wrapped wrapping key for authorized writes in this scope.
    /// The returned nonce is reserved exactly once for this key; a write key
    /// is never restored from object metadata after restart or eviction.
    ///
    /// # Errors
    /// Returns a KMS error if this backend does not support Bucket Keys, the
    /// bucket key cannot be generated, the cache is invalidated again after one retry,
    /// or the replacement key also exhausted its nonce budget.
    pub async fn bucket_key_for_write(
        &self,
        key_id: &str,
        requester: Option<&str>,
        context: &ObjectEncryptionContext,
    ) -> Result<BucketKeyWrite> {
        if !self.supports_bucket_keys() {
            return Err(KmsError::invalid_operation("Bucket Keys require Vault Transit"));
        }
        let cache = self.kms_manager.bucket_keys();
        let scope = cache.scope(key_id, requester, context);
        let key_id = Some(key_id.to_owned());
        if let Some(idle) = &cache.idle_writes
            && requester.is_some_and(|account| !account.is_empty())
        {
            return idle
                .reserve(&scope, &cache.generation, |previous, now| async move {
                    // Match the existing write permission check and obtain the version
                    // Vault uses for new writes, not just a successful decrypt.
                    let (fresh, wrapped) = self.create_data_key(&key_id, context).await?;
                    #[cfg(feature = "vault")]
                    if let Some(previous) = previous.filter(|key| {
                        key.eligible(Instant::now()) && crate::backends::vault_transit::same_write_version(&key.wrapped, &wrapped)
                    }) {
                        let opened = self.decrypt_data_key(&previous.wrapped, context).await?;
                        if previous.eligible(Instant::now()) {
                            return Ok((previous, opened));
                        }
                    }
                    #[cfg(not(feature = "vault"))]
                    let _ = previous;
                    Ok((Arc::new(WriteCandidate::new(wrapped, now)), fresh))
                })
                .await;
        }
        let (data_key, wrapped, nonce) = cache
            .reserve_write_key(&scope, || async {
                let (data_key, wrapped) = self.create_data_key(&key_id, context).await?;
                Ok(BucketKey {
                    data_key,
                    wrapped,
                    wraps: AtomicU64::new(0),
                })
            })
            .await?;
        Ok(BucketKeyWrite {
            data_key,
            wrapped,
            nonce,
            candidate: None,
        })
    }

    /// Open a Vault-wrapped bucket key after the caller has authorized the
    /// request. Read cache entries are independent of write cache entries.
    ///
    /// # Errors
    /// Returns a KMS error if the backend is unsupported, the envelope does not
    /// name the authorized key, or Vault rejects the unwrap.
    pub async fn bucket_key_for_read(
        &self,
        key_id: &str,
        requester: Option<&str>,
        wrapped: &[u8],
        context: &ObjectEncryptionContext,
    ) -> Result<DataKey> {
        if !self.supports_bucket_keys() {
            return Err(KmsError::invalid_operation("Bucket Keys require Vault Transit"));
        }
        let open = async {
            let envelope: DataKeyEnvelope = serde_json::from_slice(wrapped)
                .map_err(|_| KmsError::cryptographic_error("bucket-key", "invalid bucket key envelope"))?;
            if envelope.master_key_id != key_id || envelope.encryption_context != request_encryption_context(context) {
                return Err(KmsError::cryptographic_error(
                    "bucket-key",
                    "bucket key envelope does not match the authorized key and context",
                ));
            }
            self.decrypt_data_key(wrapped, context).await
        };
        // Readers that cannot carry the request identity must not use a
        // shared read cache (e.g. internal I/O and multipart session recovery).
        let Some(requester) = requester.filter(|account| !account.is_empty()) else {
            return open.await;
        };
        let cache = self.kms_manager.bucket_keys();
        let cache_key = (cache.scope(key_id, Some(requester), context), wrapped.to_vec());
        cache
            .reads
            .try_get_with(cache_key, open)
            .await
            .map_err(|error| (*error).clone())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::AtomicUsize;

    fn fixture_key(id: u8, wraps: u64) -> BucketKey {
        BucketKey {
            data_key: DataKey {
                plaintext_key: [id; 32],
                nonce: [0; 12],
            },
            wrapped: vec![id],
            wraps: AtomicU64::new(wraps),
        }
    }

    fn fixture_idle_scope() -> Scope {
        BucketKeyCache::with_idle_reuse(false).scope(
            "test-key",
            Some("test-writer"),
            &ObjectEncryptionContext::new("test-bucket".into(), String::new()),
        )
    }

    #[tokio::test(start_paused = true)]
    async fn idle_bucket_key_survives_write_bursts_but_not_absolute_limit() {
        let idle = IdleWrites::new();
        let scope = fixture_idle_scope();
        let generation = AtomicU64::new(0);
        let mut nonces = Vec::new();
        for step in 0..=6 {
            if step > 0 {
                tokio::time::advance(Duration::from_secs(5 * 60)).await;
            }
            let mut reservation = idle
                .reserve(&scope, &generation, |previous, now| async move {
                    assert_eq!(previous.is_some(), (1..6).contains(&step));
                    let id = if step == 6 { 2 } else { 1 };
                    let fixture = fixture_key(id, 0);
                    Ok((
                        previous.unwrap_or_else(|| Arc::new(WriteCandidate::new(fixture.wrapped, now))),
                        fixture.data_key,
                    ))
                })
                .await
                .expect("reserve for this write burst");
            assert_eq!(reservation.wrapped, [if step == 6 { 2 } else { 1 }]);
            if step != 6 {
                assert!(!nonces.contains(&reservation.nonce));
                nonces.push(reservation.nonce);
            }
            reservation.mark_wrapped();
        }
    }

    #[tokio::test(start_paused = true)]
    async fn idle_bucket_key_failed_wrap_does_not_extend_idle_deadline() {
        let idle = IdleWrites::new();
        let scope = fixture_idle_scope();
        let generation = AtomicU64::new(0);
        let create = |previous: Option<Arc<WriteCandidate>>, now| async move {
            let fixture = fixture_key(if previous.is_some() { 1 } else { 2 }, 0);
            Ok((
                previous.unwrap_or_else(|| Arc::new(WriteCandidate::new(fixture.wrapped, now))),
                fixture.data_key,
            ))
        };
        let mut first = idle.reserve(&scope, &generation, create).await.expect("initial key");
        first.mark_wrapped();
        tokio::time::advance(WRITE_IDLE / 2).await;
        let failed = idle.reserve(&scope, &generation, create).await.expect("write reservation");
        assert_eq!(first.wrapped, failed.wrapped);
        drop(failed);
        tokio::time::advance(WRITE_IDLE / 2).await;
        idle.reserve(&scope, &generation, |previous, now| async move {
            assert!(previous.is_none(), "reservation without a completed wrap must not extend idle reuse");
            create(previous, now).await
        })
        .await
        .expect("new key at the idle boundary");
    }

    #[tokio::test]
    async fn idle_bucket_key_rejects_refresh_crossing_invalidation() {
        let idle = IdleWrites::new();
        let scope = fixture_idle_scope();
        let generation = AtomicU64::new(0);
        let generation_ref = &generation;
        let result = idle
            .reserve(&scope, &generation, |_, now| async move {
                generation_ref.fetch_add(1, Ordering::Release);
                let fixture = fixture_key(1, 0);
                Ok((Arc::new(WriteCandidate::new(fixture.wrapped, now)), fixture.data_key))
            })
            .await;
        assert!(result.is_err(), "a Vault response from an old generation cannot authorize a wrap");
        assert!(idle.opened.get(&scope).await.is_none());
    }

    #[tokio::test]
    async fn exhausted_write_key_rolls_over_once_and_stale_slot_cannot_replace_successor() {
        let cache = BucketKeyCache::new();
        let context = ObjectEncryptionContext::new("test-bucket".to_owned(), String::new());
        let scope = cache.scope("test-key", Some("test-user"), &context);
        let old = cache.write_slot(&scope, |_| false).await;
        old.get_or_init(async || Ok(fixture_key(1, MAX_WRAPS - 1)))
            .await
            .as_ref()
            .expect("seeded old key");
        let calls = AtomicUsize::new(0);
        let generate = || async {
            calls.fetch_add(1, Ordering::Relaxed);
            // Yield so other requests can also contend for the successor.
            tokio::task::yield_now().await;
            Ok(fixture_key(2, 0))
        };

        let (_, last_wrapped, last_nonce) = cache
            .reserve_write_key(&scope, generate)
            .await
            .expect("last nonce under old key");
        let (one, two) = tokio::join!(cache.reserve_write_key(&scope, generate), cache.reserve_write_key(&scope, generate),);
        let (_, wrapped_one, nonce_one) = one.expect("first write after rollover");
        let (_, wrapped_two, nonce_two) = two.expect("second write after rollover");
        assert_eq!(last_wrapped, [1]);
        assert_eq!(&last_nonce[4..], &(MAX_WRAPS - 1).to_be_bytes());
        assert_eq!(wrapped_one, [2]);
        assert_eq!(wrapped_two, wrapped_one);
        assert_ne!(nonce_one, nonce_two);
        let successor = cache.write_slot(&scope, |_| false).await;
        let after_stale_rollover = cache.write_slot(&scope, |current| Arc::ptr_eq(current, &old)).await;
        assert!(Arc::ptr_eq(&successor, &after_stale_rollover));
        assert_eq!(calls.load(Ordering::Relaxed), 1);
    }

    #[tokio::test]
    async fn invalidation_during_rollover_retries_with_a_fresh_generation() {
        let cache = BucketKeyCache::new();
        let context = ObjectEncryptionContext::new("test-bucket".to_owned(), String::new());
        let scope = cache.scope("test-key", Some("test-user"), &context);
        let old = cache.write_slot(&scope, |_| false).await;
        old.get_or_init(async || Ok(fixture_key(1, MAX_WRAPS)))
            .await
            .as_ref()
            .expect("seeded exhausted key");
        let calls = AtomicUsize::new(0);
        let (_, wrapped, nonce) = cache
            .reserve_write_key(&scope, || async {
                match calls.fetch_add(1, Ordering::Relaxed) {
                    0 => {
                        cache.invalidate();
                        Ok(fixture_key(2, 0))
                    }
                    1 => Ok(fixture_key(3, 0)),
                    _ => panic!("generation recovery must be bounded"),
                }
            })
            .await
            .expect("retry with a fresh key after invalidation");
        assert_eq!(wrapped, [3]);
        assert_eq!(nonce, [0; 12]);

        let fresh_scope = cache.scope("test-key", Some("test-user"), &context);
        let (_, cached, next_nonce) = cache
            .reserve_write_key(&fresh_scope, || async { panic!("the replacement must be shared") })
            .await
            .expect("reuse key from the new generation");
        assert_eq!(cached, wrapped);
        assert_ne!(next_nonce, nonce);
        assert_eq!(calls.load(Ordering::Relaxed), 2);
    }

    #[tokio::test]
    async fn a_second_invalidation_fails_instead_of_retrying_again() {
        let cache = BucketKeyCache::new();
        let context = ObjectEncryptionContext::new("test-bucket".to_owned(), String::new());
        let scope = cache.scope("test-key", None, &context);
        let calls = AtomicUsize::new(0);
        let result = cache
            .reserve_write_key(&scope, || async {
                calls.fetch_add(1, Ordering::Relaxed);
                cache.invalidate();
                Ok(fixture_key(1, 0))
            })
            .await;
        assert!(matches!(result, Err(KmsError::BackendError { .. })));
        assert_eq!(calls.load(Ordering::Relaxed), 2);
    }

    #[tokio::test]
    async fn invalidation_retry_does_not_retry_a_backend_error() {
        for invalidates_first in [false, true] {
            let cache = BucketKeyCache::new();
            let context = ObjectEncryptionContext::new("test-bucket".to_owned(), String::new());
            let scope = cache.scope("test-key", None, &context);
            let calls = AtomicUsize::new(0);
            let result = cache
                .reserve_write_key(&scope, || async {
                    if calls.fetch_add(1, Ordering::Relaxed) == 0 && invalidates_first {
                        cache.invalidate();
                        return Ok(fixture_key(1, 0));
                    }
                    Err(KmsError::backend_error("fixture backend failure"))
                })
                .await;
            assert!(matches!(result, Err(KmsError::BackendError { message }) if message == "fixture backend failure"));
            assert_eq!(calls.load(Ordering::Relaxed), 1 + usize::from(invalidates_first));
        }
    }
}
