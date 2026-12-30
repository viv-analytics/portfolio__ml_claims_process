from conftest import BLOCK

from claims.data import FEATURES, build_policies, leading_claim_block


def test_block_is_found_and_removed(tables, policies):
    assert leading_claim_block(tables[0]) == BLOCK
    assert len(policies) == len(tables[0]) - BLOCK


def test_counts_come_from_the_cost_table(tables):
    df = build_policies(*tables)
    assert df["Claims"].sum() == len(tables[1])
    assert abs(df["Amount"].sum() - tables[1]["ClaimAmount"].sum()) < 1e-6
    assert ((df["Claims"] == 0) == (df["Amount"] == 0)).all()


def test_exposure_is_at_most_one_year(policies):
    assert policies["Exposure"].max() <= 1


def test_equal_profiles_share_a_fold(policies):
    assert (policies.groupby(FEATURES, observed=True)["fold"].nunique() == 1).all()
    assert policies["fold"].nunique() == 5


def test_claims_carry_the_fold_of_their_policy(policies, claims):
    fold = policies.set_index("IDpol")["fold"]
    assert (claims["fold"].to_numpy() == fold[claims["IDpol"]].to_numpy()).all()
