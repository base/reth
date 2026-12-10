use alloy_primitives::{
    keccak256,
    map::{B256Map, HashSet},
    Address, BlockNumber, B256,
};
use core::ops::RangeInclusive;
use reth_db_api::{
    cursor::DbCursorRO,
    models::{AccountBeforeTx, BlockNumberAddress},
    tables,
    transaction::DbTx,
};
use reth_storage_api::{ChangeSetReader, DBProvider, StorageChangeSetReader};
use reth_storage_errors::provider::ProviderError;
use reth_trie::{
    keccak256_batch_with,
    prefix_set::{PrefixSetMut, TriePrefixSets},
    Nibbles,
};

/// Load prefix sets using a provider that implements [`ChangeSetReader`]. This function can read
/// changesets from both static files and database.
pub fn load_prefix_sets_with_provider<Provider>(
    provider: &Provider,
    range: RangeInclusive<BlockNumber>,
) -> Result<TriePrefixSets, ProviderError>
where
    Provider: ChangeSetReader + StorageChangeSetReader + DBProvider,
{
    let tx = provider.tx_ref();

    // Initialize prefix sets.
    let mut account_prefix_set = PrefixSetMut::default();
    let mut storage_prefix_sets = B256Map::<PrefixSetMut>::default();
    let mut destroyed_accounts = HashSet::default();

    // Get account changesets using the provider (handles static files + database)
    let account_changesets = provider.account_changesets_range(*range.start()..*range.end() + 1)?;
    let mut hashed_addresses = Vec::with_capacity(account_changesets.len());
    keccak256_batch_with(
        account_changesets,
        |(_, AccountBeforeTx { address, .. })| *address,
        |_, hashed_address| hashed_addresses.push(hashed_address),
    );
    hashed_addresses.sort_unstable();
    hashed_addresses.dedup();

    // We still need direct access to HashedAccounts table
    let mut account_hashed_state_cursor = tx.cursor_read::<tables::HashedAccounts>()?;

    for hashed_address in hashed_addresses {
        account_prefix_set.insert(Nibbles::unpack(hashed_address));
        if account_hashed_state_cursor.seek_exact(hashed_address)?.is_none() {
            destroyed_accounts.insert(hashed_address);
        }
    }

    // Walk storage changesets using the provider (handles static files + database)
    let storage_changesets = provider.storage_changesets_range(range)?;
    // Rows are ordered by `BlockNumberAddress`, so all slots of one account arrive consecutively.
    // Memoizing the last address avoids re-hashing it once per slot; the repeated account prefix
    // insert can be skipped because `PrefixSetMut::freeze` deduplicates anyway.
    let mut last_address: Option<(Address, B256)> = None;
    keccak256_batch_with(
        storage_changesets,
        |(_, storage_entry)| storage_entry.key,
        |(BlockNumberAddress((_, address)), _), hashed_slot| {
            let hashed_address = match last_address {
                Some((last, hashed)) if last == address => hashed,
                _ => {
                    let hashed = keccak256(address);
                    account_prefix_set.insert(Nibbles::unpack(hashed));
                    last_address = Some((address, hashed));
                    hashed
                }
            };
            storage_prefix_sets
                .entry(hashed_address)
                .or_default()
                .insert(Nibbles::unpack(hashed_slot));
        },
    );

    Ok(TriePrefixSets {
        account_prefix_set: account_prefix_set.freeze(),
        storage_prefix_sets: storage_prefix_sets
            .into_iter()
            .map(|(k, v)| (k, v.freeze()))
            .collect(),
        destroyed_accounts,
    })
}
