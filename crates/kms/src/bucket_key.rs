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
use tokio::sync::OnceCell;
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

    #[cfg(feature = "vault")]
    fn can_reopen_for_write_window(&self, now: Instant) -> bool {
        // Do not publish a reopened key that can expire before its shared plaintext window.
        self.eligible(now + BUCKET_KEY_TTL)
    }

    fn within_time_limits(&self, now: Instant) -> bool {
        now.duration_since(self.created) < WRITE_MAX_AGE
            && self
                .last_wrap
                .lock()
                .is_ok_and(|last| now.saturating_duration_since(*last) < WRITE_IDLE)
    }
}

struct OpenWriteKey {
    candidate: Arc<WriteCandidate>,
    data_key: DataKey,
    validated_at: Instant,
}

impl OpenWriteKey {
    fn new(candidate: Arc<WriteCandidate>, data_key: DataKey, validated_at: Instant) -> Self {
        Self {
            candidate,
            data_key,
            validated_at,
        }
    }

    fn within_time_limits(&self, now: Instant) -> bool {
        now.duration_since(self.validated_at) < BUCKET_KEY_TTL && self.candidate.within_time_limits(now)
    }

    fn can_reserve(&self) -> bool {
        self.candidate.wraps.load(Ordering::Relaxed) < MAX_WRAPS && self.within_time_limits(Instant::now())
    }
}

type IdleOpenSlot = Arc<OnceCell<Result<Option<OpenWriteKey>>>>;

struct IdleWrites {
    candidates: Cache<Scope, Arc<WriteCandidate>>,
    opened: Cache<Scope, IdleOpenSlot>,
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

    async fn open_slot(&self, scope: &Scope, replace: impl FnMut(&IdleOpenSlot) -> bool + Send) -> IdleOpenSlot {
        self.opened
            .entry_by_ref(scope)
            .or_insert_with_if(async { Arc::new(OnceCell::new()) }, replace)
            .await
            .into_value()
    }

    async fn reserve<F>(
        &self,
        scope: &Scope,
        generation: &AtomicU64,
        refresh: impl Fn(Option<Arc<WriteCandidate>>, Instant) -> F + Send + Sync,
    ) -> Result<BucketKeyWrite>
    where
        F: Future<Output = Result<OpenWriteKey>> + Send,
    {
        if let Some(reservation) = self.try_reserve(scope, generation, &refresh).await? {
            return Ok(reservation);
        }
        let current = Scope {
            generation: generation.load(Ordering::Acquire),
            ..scope.clone()
        };
        self.try_reserve(&current, generation, &refresh)
            .await?
            .ok_or_else(|| KmsError::backend_error("SSE-KMS bucket key cache invalidated again during write"))
    }

    // None is reserved for invalidation; backend errors must not trigger a retry.
    async fn try_reserve<F>(
        &self,
        scope: &Scope,
        generation: &AtomicU64,
        refresh: &(impl Fn(Option<Arc<WriteCandidate>>, Instant) -> F + Send + Sync),
    ) -> Result<Option<BucketKeyWrite>>
    where
        F: Future<Output = Result<OpenWriteKey>> + Send,
    {
        let mut slot = self
            .open_slot(scope, |slot| match slot.get() {
                None => false,
                Some(Ok(Some(opened))) => !opened.can_reserve(),
                Some(_) => true,
            })
            .await;
        for attempt in 0..2 {
            if scope.generation != generation.load(Ordering::Acquire) {
                return Ok(None);
            }
            let result = slot
                .get_or_init(|| async {
                    let previous = self.candidates.get(scope).await;
                    if scope.generation != generation.load(Ordering::Acquire) {
                        return Ok(None);
                    }
                    let now = Instant::now();
                    let previous = previous.filter(|key| key.eligible(now));
                    let opened = refresh(previous.clone(), now).await?;
                    if scope.generation != generation.load(Ordering::Acquire) {
                        return Ok(None);
                    }
                    // Reopening an evicted candidate must not re-admit it. In-flight
                    // holders still share its nonce counter until their reservations finish.
                    if !previous
                        .as_ref()
                        .is_some_and(|previous| Arc::ptr_eq(previous, &opened.candidate))
                    {
                        self.candidates.insert(scope.clone(), opened.candidate.clone()).await;
                    }
                    if scope.generation != generation.load(Ordering::Acquire) {
                        return Ok(None);
                    }
                    Ok(Some(opened))
                })
                .await;
            let Some(opened) = result.as_ref().map_err(Clone::clone)? else {
                return Ok(None);
            };
            if scope.generation != generation.load(Ordering::Acquire) {
                return Ok(None);
            }
            if opened.within_time_limits(Instant::now())
                && let Some(nonce) = reserve_nonce(&opened.candidate.wraps)
            {
                if scope.generation != generation.load(Ordering::Acquire) {
                    return Ok(None);
                }
                if opened.within_time_limits(Instant::now()) {
                    return Ok(Some(BucketKeyWrite {
                        data_key: opened.data_key.clone(),
                        wrapped: opened.candidate.wrapped.clone(),
                        nonce,
                        candidate: Some(opened.candidate.clone()),
                    }));
                }
            }
            if attempt == 0 {
                slot = self.open_slot(scope, |current| Arc::ptr_eq(current, &slot)).await;
            }
        }
        Err(KmsError::backend_error("SSE-KMS bucket key write reservation expired or exhausted"))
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
            let key_id = &key_id;
            return idle
                .reserve(&scope, &cache.generation, |previous, now| async move {
                    // Match the existing write permission check and obtain the version
                    // Vault uses for new writes, not just a successful decrypt.
                    let (fresh, wrapped) = self.create_data_key(key_id, context).await?;
                    // A fallback keeps the fresh key's own validation time.
                    let fresh_validated_at = Instant::now();
                    #[cfg(feature = "vault")]
                    if let Some(previous) = previous.filter(|key| {
                        key.can_reopen_for_write_window(Instant::now())
                            && crate::backends::vault_transit::same_write_version(&key.wrapped, &wrapped)
                    }) && let Ok(data_key) = self.reopen_bucket_key(&previous.wrapped, context).await
                    {
                        let opened = OpenWriteKey::new(previous, data_key, Instant::now());
                        if opened.candidate.can_reopen_for_write_window(opened.validated_at) {
                            return Ok(opened);
                        }
                    }
                    #[cfg(not(feature = "vault"))]
                    let _ = previous;
                    Ok(OpenWriteKey::new(Arc::new(WriteCandidate::new(wrapped, now)), fresh, fresh_validated_at))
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

    fn fixture_opened_key(id: u8, candidate: Option<Arc<WriteCandidate>>, created: Instant) -> OpenWriteKey {
        let fixture = fixture_key(id, 0);
        OpenWriteKey::new(
            candidate.unwrap_or_else(|| Arc::new(WriteCandidate::new(fixture.wrapped, created))),
            fixture.data_key,
            Instant::now(),
        )
    }

    #[tokio::test(start_paused = true)]
    async fn idle_bucket_key_slow_refresh_shares_key_and_starts_ttl_at_validation() {
        let idle = IdleWrites::new();
        let scope = fixture_idle_scope();
        let generation = AtomicU64::new(0);
        let calls = AtomicUsize::new(0);
        let refresh = |_, now| {
            calls.fetch_add(1, Ordering::Relaxed);
            async move {
                tokio::time::sleep(BUCKET_KEY_TTL + Duration::from_secs(1)).await;
                Ok(fixture_opened_key(1, None, now))
            }
        };

        let (one, two) = tokio::join!(idle.reserve(&scope, &generation, refresh), idle.reserve(&scope, &generation, refresh));
        let one = one.expect("a slow successful refresh must return a write reservation");
        let two = two.expect("the waiter's reservation must also succeed");
        assert_eq!(one.wrapped, two.wrapped);
        assert_ne!(one.nonce, two.nonce);
        assert_eq!(calls.load(Ordering::Relaxed), 1, "both writes share the successful refresh");

        tokio::time::advance(BUCKET_KEY_TTL - Duration::from_secs(1)).await;
        idle.reserve(&scope, &generation, refresh)
            .await
            .expect("reuse still-valid material");
        assert_eq!(calls.load(Ordering::Relaxed), 1);
        tokio::time::advance(Duration::from_secs(1)).await;
        idle.reserve(&scope, &generation, refresh)
            .await
            .expect("refresh at the fixed deadline");
        assert_eq!(calls.load(Ordering::Relaxed), 2, "a cache hit must not extend validation");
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
                    Ok(fixture_opened_key(id, previous, now))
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
            Ok(fixture_opened_key(if previous.is_some() { 1 } else { 2 }, previous, now))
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
    async fn idle_bucket_key_retries_refresh_invalidation_once_in_the_current_generation() {
        for invalidate_again in [false, true] {
            let idle = IdleWrites::new();
            let scope = fixture_idle_scope();
            let generation = AtomicU64::new(0);
            let calls = AtomicUsize::new(0);
            let result = idle
                .reserve(&scope, &generation, |previous, now| {
                    let call = calls.fetch_add(1, Ordering::Relaxed);
                    if call == 0 || invalidate_again {
                        generation.fetch_add(1, Ordering::Release);
                    }
                    async move {
                        assert!(previous.is_none(), "the prior generation must not supply a candidate");
                        Ok(fixture_opened_key(if call == 0 { 1 } else { 2 }, None, now))
                    }
                })
                .await;
            if invalidate_again {
                assert!(matches!(result, Err(KmsError::BackendError { .. })));
            } else {
                let reservation = result.expect("the new generation must be able to write");
                assert_eq!(reservation.wrapped, [2]);
                assert_eq!(reservation.nonce, [0; 12]);
            }
            assert_eq!(calls.load(Ordering::Relaxed), 2);
            assert!(
                idle.candidates.get(&scope).await.is_none(),
                "the old generation must not publish a candidate"
            );
        }
    }

    #[tokio::test]
    async fn idle_bucket_key_completes_in_flight_write_without_readmitting_an_evicted_candidate() {
        let idle = IdleWrites::new();
        let scope = fixture_idle_scope();
        let generation = AtomicU64::new(0);
        let first = idle
            .reserve(&scope, &generation, |_, now| async move { Ok(fixture_opened_key(1, None, now)) })
            .await
            .expect("initial write");
        idle.opened.invalidate(&scope).await;
        let idle_ref = &idle;
        let scope_ref = &scope;
        let next = idle
            .reserve(&scope, &generation, |previous, now| async move {
                let previous = previous.expect("retained candidate");
                idle_ref.candidates.invalidate(scope_ref).await;
                idle_ref.opened.invalidate(scope_ref).await;
                Ok(fixture_opened_key(1, Some(previous), now))
            })
            .await
            .expect("an eviction must not fail an already validated write");
        assert_eq!(first.wrapped, next.wrapped);
        assert_ne!(first.nonce, next.nonce);
        assert!(idle.candidates.get(&scope).await.is_none());
        assert!(idle.opened.get(&scope).await.is_none());
        let fresh = idle
            .reserve(&scope, &generation, |previous, now| async move {
                assert!(previous.is_none(), "evicted candidate must not be restored");
                Ok(fixture_opened_key(2, None, now))
            })
            .await
            .expect("a later write can create a fresh candidate");
        assert_eq!(fresh.wrapped, [2]);
    }

    #[tokio::test]
    async fn idle_bucket_key_waiters_share_backend_failure_and_later_write_can_retry() {
        let idle = IdleWrites::new();
        let scope = fixture_idle_scope();
        let generation = AtomicU64::new(0);
        let calls = AtomicUsize::new(0);
        let started = tokio::sync::Notify::new();
        let finish = tokio::sync::Notify::new();
        let refresh = |_, _| async {
            if calls.fetch_add(1, Ordering::Relaxed) == 0 {
                started.notify_one();
                finish.notified().await;
            }
            Err(KmsError::backend_error("fixture Vault unavailable"))
        };
        let (first, waiting) = tokio::time::timeout(Duration::from_secs(5), async {
            tokio::join!(idle.reserve(&scope, &generation, refresh), async {
                started.notified().await;
                let mut waiting: Vec<_> = (0..49)
                    .map(|_| Box::pin(idle.reserve(&scope, &generation, refresh)))
                    .collect();
                std::future::poll_fn(|cx| {
                    for request in &mut waiting {
                        assert!(request.as_mut().poll(cx).is_pending());
                    }
                    std::task::Poll::Ready(())
                })
                .await;
                finish.notify_one();
                let mut results = Vec::new();
                for request in waiting {
                    results.push(request.await);
                }
                results
            })
        })
        .await
        .expect("all writes must finish after the shared refresh");
        for result in std::iter::once(first).chain(waiting) {
            assert!(matches!(result, Err(KmsError::BackendError { message }) if message == "fixture Vault unavailable"));
        }
        assert_eq!(calls.load(Ordering::Relaxed), 1, "50 waiters must not serialize 50 Vault requests");
        let recovered = idle
            .reserve(&scope, &generation, |_, now| async move { Ok(fixture_opened_key(2, None, now)) })
            .await
            .expect("a later write can refresh after the failed cohort");
        assert_eq!(recovered.wrapped, [2]);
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
