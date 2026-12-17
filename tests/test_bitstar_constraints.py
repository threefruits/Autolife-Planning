"""BIT* samples and traverses projected constraints, including soft costs."""
import numpy as np
import pytest

from autolife_planning.autolife import HOME_JOINTS
from autolife_planning.planning import Constraint, Cost, MotionPlanner, SymbolicContext
from autolife_planning.types import PlannerConfig


@pytest.mark.parametrize('with_costs',[False,True])
def test_bitstar_keeps_a_joint_on_its_constraint_manifold(with_costs):
    ctx=SymbolicContext('autolife_left_arm')
    start=HOME_JOINTS[ctx.active_indices].copy()
    goal=start.copy();goal[1]+=.03
    constraint=Constraint(residual=ctx.q[0]-float(start[0]),q_sym=ctx.q,
                          name='bitstar_fixed_shoulder')
    costs=None
    if with_costs:
        costs=[Cost(expression=(ctx.q[2]-float(start[2]))**2,q_sym=ctx.q,name='bitstar_posture_a'),
               Cost(expression=(ctx.q[3]-float(start[3]))**2,q_sym=ctx.q,name='bitstar_posture_b')]
    planner=MotionPlanner('autolife_left_arm',
        config=PlannerConfig(planner_name='bitstar',time_limit=.5,
                             simplify=False,interpolate=True,resolution=64.),
        constraints=[constraint],costs=costs)
    result=planner.plan(start,goal)
    assert result.success and result.path is not None
    np.testing.assert_allclose(result.path[0],start,atol=1e-5)
    np.testing.assert_allclose(result.path[-1],goal,atol=1e-5)
    assert np.max(np.abs(result.path[:,0]-start[0]))<1e-4


def test_bitstar_rejects_unsupported_constraint_intersections_cleanly():
    import casadi as ca
    ctx=SymbolicContext('autolife_left_arm');start=HOME_JOINTS[ctx.active_indices].copy()
    goal=start.copy();goal[2]+=.03
    constraint=Constraint(residual=ca.vertcat(ctx.q[0]-float(start[0]),ctx.q[1]-float(start[1])),
                          q_sym=ctx.q,name='bitstar_two_joint_constraints')
    planner=MotionPlanner('autolife_left_arm',
        config=PlannerConfig(planner_name='bitstar',time_limit=.1),constraints=[constraint])
    with pytest.raises(ValueError,match='one scalar constraint'):
        planner.plan(start,goal)
