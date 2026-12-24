# Copyright 2025 Bytedance Ltd. and/or its affiliates
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import unittest

import pytest
import torch

import verl.trainer.ppo.core_algos
from verl.trainer.ppo.core_algos import get_adv_estimator_fn, register_adv_est


def mock_test_fn():
    pass


class TestRegisterAdvEst(unittest.TestCase):
    def setUp(self):
        """Clear the registry before each test"""
        verl.trainer.ppo.core_algos.ADV_ESTIMATOR_REGISTRY.clear()
        verl.trainer.ppo.core_algos.ADV_ESTIMATOR_REGISTRY = {
            "gae": lambda x: x * 2,
            "vtrace": lambda x: x + 1,
        }
        self.ADV_ESTIMATOR_REGISTRY = verl.trainer.ppo.core_algos.ADV_ESTIMATOR_REGISTRY

    def tearDown(self) -> None:
        verl.trainer.ppo.core_algos.ADV_ESTIMATOR_REGISTRY.clear()
        return super().tearDown()

    def test_register_new_function(self):
        """Test registering a new function with a string name"""

        @register_adv_est("test_estimator")
        def test_fn():
            pass

        self.assertIn("test_estimator", self.ADV_ESTIMATOR_REGISTRY)
        self.assertEqual(self.ADV_ESTIMATOR_REGISTRY["test_estimator"], test_fn)

    def test_register_with_enum(self):
        """Test registering with an enum value (assuming AdvantageEstimator exists)"""
        from enum import Enum

        class AdvantageEstimator(Enum):
            TEST = "test_enum_estimator"

        @register_adv_est(AdvantageEstimator.TEST)
        def test_fn():
            pass

        self.assertIn("test_enum_estimator", self.ADV_ESTIMATOR_REGISTRY)
        self.assertEqual(self.ADV_ESTIMATOR_REGISTRY["test_enum_estimator"], test_fn)

    def test_duplicate_registration_same_function(self):
        """Test that registering the same function twice doesn't raise an error"""
        register_adv_est("duplicate_test")(mock_test_fn)
        register_adv_est("duplicate_test")(mock_test_fn)

        self.assertEqual(self.ADV_ESTIMATOR_REGISTRY["duplicate_test"], mock_test_fn)

    def test_duplicate_registration_different_function(self):
        """Test that registering different functions with same name raises ValueError"""

        @register_adv_est("conflict_test")
        def test_fn1():
            pass

        with self.assertRaises(ValueError):

            @register_adv_est("conflict_test")
            def test_fn2():
                pass

    def test_decorator_preserves_function(self):
        """Test that the decorator returns the original function"""

        def test_fn():
            return "original"

        decorated = register_adv_est("preserve_test")(test_fn)
        self.assertEqual(decorated(), "original")

    def test_multiple_registrations(self):
        """Test registering multiple different functions"""
        init_adv_count = len(self.ADV_ESTIMATOR_REGISTRY)

        @register_adv_est("estimator1")
        def fn1():
            pass

        @register_adv_est("estimator2")
        def fn2():
            pass

        self.assertEqual(len(self.ADV_ESTIMATOR_REGISTRY), 2 + init_adv_count)
        self.assertEqual(self.ADV_ESTIMATOR_REGISTRY["estimator1"], fn1)
        self.assertEqual(self.ADV_ESTIMATOR_REGISTRY["estimator2"], fn2)

    def test_get_adv_estimator_fn_valid_names(self):
        """Test that valid names return the correct function from registry."""
        # Test GAE
        gae_fn = get_adv_estimator_fn("gae")
        assert gae_fn(5) == 10  # 5 * 2 = 10

        # Test Vtrace
        vtrace_fn = get_adv_estimator_fn("vtrace")
        assert vtrace_fn(5) == 6  # 5 + 1 = 6

    def test_get_adv_estimator_fn_invalid_name(self):
        """Test that invalid names raise ValueError."""
        with pytest.raises(ValueError) as excinfo:
            get_adv_estimator_fn("invalid_name")
        assert "Unknown advantage estimator simply: invalid_name" in str(excinfo.value)

    def test_get_adv_estimator_fn_case_sensitive(self):
        """Test that name lookup is case-sensitive."""
        with pytest.raises(ValueError):
            get_adv_estimator_fn("GAE")  # Different case


@pytest.mark.parametrize("second_depth", [2, 3])
def test_iterative_branching_separates_independent_prefixes(second_depth):
    # Two independent rollouts branch at the same or different depths.
    # All descendants of the first are correct, all of the second incorrect.
    tree = {
        "n_per_prompt": 4,
        "per_sample": [
            {"parent_traj": -1, "branch_pos": -1},
            {"parent_traj": 0, "branch_pos": 2},
            {"parent_traj": -1, "branch_pos": 0},
            {"parent_traj": 2, "branch_pos": second_depth},
        ],
    }
    rewards = torch.zeros(4, 5)
    rewards[:2, -1] = 1
    advantages, _ = verl.trainer.ppo.core_algos.compute_grpo_iterative_branching_outcome_advantage(
        rewards, torch.ones_like(rewards), tree_metadata=tree, config={"length_penalty": 0}
    )
    expected = torch.zeros_like(rewards)
    expected[:2, :2] = 0.5
    expected[2:, :second_depth] = -0.5
    torch.testing.assert_close(advantages, expected)


def test_iterative_branching_shared_ancestor_with_distinct_children():
    # Rollout 1 forks from 0 at depth 1. Each then forks again at depth 3.
    tree = {
        "n_per_prompt": 4,
        "per_sample": [
            {"prompt_index": 0, "parent_traj": -1, "branch_pos": -1},
            {"prompt_index": 0, "parent_traj": 0, "branch_pos": 1},
            {"prompt_index": 0, "parent_traj": 0, "branch_pos": 3},
            {"prompt_index": 0, "parent_traj": 1, "branch_pos": 3},
        ],
    }
    rewards = torch.zeros(4, 5)
    rewards[::2, -1] = 1
    advantages, _ = verl.trainer.ppo.core_algos.compute_grpo_iterative_branching_outcome_advantage(
        rewards, torch.ones_like(rewards), tree_metadata=tree, config={"length_penalty": 0}
    )
    expected = torch.zeros_like(rewards)
    expected[::2, 1:3] = 0.5
    expected[1::2, 1:3] = -0.5
    torch.testing.assert_close(advantages, expected)


@pytest.mark.parametrize(
    "shared_depth, alpha, expected_suffix",
    [(0, 1, 1 / 3), (1, 1, 0.3), (2, 1, 0.25), (0, 2, 2 / 9), (0, 0, 0.5)],
)
def test_length_penalty_uses_deepest_shared_node(shared_depth, alpha, expected_suffix):
    # Rollouts 0 and 2 are correct, with lengths 4 and 6. Both have a pivot
    # at depth 2, but those pivots coincide only when shared_depth is 2.
    tree = {
        "n_per_prompt": 4,
        "per_sample": [
            {"parent_traj": -1, "branch_pos": -1},
            {"parent_traj": 0, "branch_pos": 2},
            {"parent_traj": 0 if shared_depth else -1, "branch_pos": shared_depth},
            {"parent_traj": 2, "branch_pos": 2},
        ],
    }
    mask = torch.ones(4, 6)
    mask[[0, 1, 3], 4:] = 0
    rewards = torch.zeros_like(mask)
    rewards[0, 3] = rewards[2, 5] = 1
    advantages, returns = verl.trainer.ppo.core_algos.compute_grpo_iterative_branching_outcome_advantage(
        rewards, mask, tree_metadata=tree, config={"length_penalty": alpha}
    )
    expected = torch.zeros_like(mask)
    expected[0, 2:4] = 0.5
    expected[1, 2:4] = expected[3, 2:4] = -0.5
    expected[2, 2:] = expected_suffix
    torch.testing.assert_close(advantages, expected)
    torch.testing.assert_close(returns, expected)


if __name__ == "__main__":
    unittest.main()
