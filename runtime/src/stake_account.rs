#[cfg(feature = "dev-context-only-utils")]
use qualifier_attr::qualifiers;
use {
    solana_account::{AccountSharedData, ReadableAccount, WINCODE_CONFIG},
    solana_clock::Epoch,
    solana_instruction_error::InstructionError,
    solana_pubkey::Pubkey,
    solana_stake_interface::{
        program as stake_program,
        state::{Delegation, Stake, StakeStateV2},
    },
    std::marker::PhantomData,
    thiserror::Error,
};

/// Cached fields from a delegated stake account.
///
/// Unpacks the live fields of [`Stake`] (omitting `Delegation`'s unused 8-byte
/// reserved field) so the struct fits in 80 bytes, keeping `imbl::HashMap`
/// nodes within jemalloc's 2 KiB / 4 KiB size classes.
///
/// Generic type T enforces type-safety so that `StakeAccount<Delegation>` can
/// only represent a stake-state which is a Delegation.
#[derive(Clone, Copy, Debug, Default)]
pub struct StakeAccount<T> {
    voter_pubkey: Pubkey,
    stake: u64,
    activation_epoch: Epoch,
    deactivation_epoch: Epoch,
    credits_observed: u64,
    lamports: u64,
    data_len: usize,
    _phantom: PhantomData<T>,
}

const _: () = assert!(std::mem::size_of::<StakeAccount<Delegation>>() == 80);

#[derive(Debug, Error)]
pub enum Error {
    #[error(transparent)]
    InstructionError(#[from] InstructionError),
    #[error("Invalid delegation: {0:?}")]
    InvalidDelegation(Box<StakeStateV2>),
    #[error("Invalid stake account owner: {0}")]
    InvalidOwner(/*owner:*/ Pubkey),
}

impl<T> StakeAccount<T> {
    #[inline]
    #[cfg_attr(feature = "dev-context-only-utils", qualifiers(pub))]
    pub(crate) fn lamports(&self) -> u64 {
        self.lamports
    }

    #[inline]
    #[cfg_attr(feature = "dev-context-only-utils", qualifiers(pub))]
    pub(crate) fn data_len(&self) -> usize {
        self.data_len
    }
}

impl StakeAccount<Delegation> {
    #[inline]
    #[cfg_attr(feature = "dev-context-only-utils", qualifiers(pub))]
    pub(crate) fn delegation(&self) -> Delegation {
        Delegation {
            voter_pubkey: self.voter_pubkey,
            stake: self.stake,
            activation_epoch: self.activation_epoch,
            deactivation_epoch: self.deactivation_epoch,
            ..Delegation::default()
        }
    }

    #[inline]
    #[cfg_attr(feature = "dev-context-only-utils", qualifiers(pub))]
    pub(crate) fn stake(&self) -> Stake {
        Stake {
            delegation: self.delegation(),
            credits_observed: self.credits_observed,
        }
    }

    pub(crate) fn try_from_account(account: &impl ReadableAccount) -> Result<Self, Error> {
        if account.owner() != &stake_program::id() {
            return Err(Error::InvalidOwner(*account.owner()));
        }
        let stake_state: StakeStateV2 = wincode::config::deserialize(account.data(), WINCODE_CONFIG)
            .map_err(|_| InstructionError::InvalidAccountData)?;
        let Some(stake) = stake_state.stake() else {
            return Err(Error::InvalidDelegation(Box::new(stake_state)));
        };
        Ok(Self {
            voter_pubkey: stake.delegation.voter_pubkey,
            stake: stake.delegation.stake,
            activation_epoch: stake.delegation.activation_epoch,
            deactivation_epoch: stake.delegation.deactivation_epoch,
            credits_observed: stake.credits_observed,
            lamports: account.lamports(),
            data_len: account.data().len(),
            _phantom: PhantomData,
        })
    }
}

impl TryFrom<AccountSharedData> for StakeAccount<Delegation> {
    type Error = Error;
    fn try_from(account: AccountSharedData) -> Result<Self, Self::Error> {
        Self::try_from_account(&account)
    }
}

impl<S, T> PartialEq<StakeAccount<S>> for StakeAccount<T> {
    fn eq(&self, other: &StakeAccount<S>) -> bool {
        let StakeAccount {
            voter_pubkey,
            stake,
            activation_epoch,
            deactivation_epoch,
            credits_observed,
            lamports,
            data_len,
            _phantom,
        } = other;
        voter_pubkey == &self.voter_pubkey
            && stake == &self.stake
            && activation_epoch == &self.activation_epoch
            && deactivation_epoch == &self.deactivation_epoch
            && credits_observed == &self.credits_observed
            && lamports == &self.lamports
            && data_len == &self.data_len
    }
}
