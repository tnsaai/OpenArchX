# Copyright 2018 The OPENARCHX Authors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.


from openarchx._src.interpreters.partial_eval import (
  DynamicJaxprTracer as DynamicJaxprTracer,
  JaxprTracer as JaxprTracer,
  PartialVal as PartialVal,
  Val as Val,
  custom_partial_eval_rules as custom_partial_eval_rules,
  dce_openarchxpr as dce_openarchxpr,
  dce_openarchxpr_call_rule as dce_openarchxpr_call_rule,
  dce_openarchxpr_closed_call_rule as dce_openarchxpr_closed_call_rule,
  dce_openarchxpr_consts as dce_openarchxpr_consts,
  dce_rules as dce_rules,
  partial_eval_openarchxpr_custom_rules as partial_eval_openarchxpr_custom_rules,
  trace_to_openarchxpr_dynamic as trace_to_openarchxpr_dynamic,
  trace_to_openarchxpr_nounits as trace_to_openarchxpr_nounits,
)


_deprecations = {
  # Remove in v0.10.0
  "Const": (
    "openarchx.interpreters.partial_eval.Const is deprecated.",
    None,
  ),
  "ConstFoldRule": (
    "openarchx.interpreters.partial_eval.ConstFoldRule is deprecated.",
    None,
  ),
  "ConstVar": (
    "openarchx.interpreters.partial_eval.ConstVar is deprecated.",
    None,
  ),
  "DCERule": (
    "openarchx.interpreters.partial_eval.DCERule is deprecated.",
    None,
  ),
  "DynamicJaxprTrace": (
    "openarchx.interpreters.partial_eval.DynamicJaxprTrace is deprecated.",
    None,
  ),
  "ForwardingRule": (
    "openarchx.interpreters.partial_eval.ForwardingRule is deprecated.",
    None,
  ),
  "FreeVar": (
    "openarchx.interpreters.partial_eval.FreeVar is deprecated.",
    None,
  ),
  "Jaxpr": (
    (
        "openarchx.interpreters.partial_eval.Jaxpr is deprecated. Use"
        " openarchx.extend.core.Jaxpr, and please note that you must"
        " `import openarchx.extend` explicitly."
    ),
    None,
  ),
  "JaxprEqnRecipe": (
    "openarchx.interpreters.partial_eval.JaxprEqnRecipe is deprecated.",
    None,
  ),
  "JaxprStackFrame": (
    "openarchx.interpreters.partial_eval.JaxprStackFrame is deprecated.",
    None,
  ),
  "JaxprTrace": (
    "openarchx.interpreters.partial_eval.JaxprTrace is deprecated.",
    None,
  ),
  "JaxprTracerRecipe": (
    "openarchx.interpreters.partial_eval.JaxprTracerRecipe is deprecated.",
    None,
  ),
  "LambdaBinding": (
    "openarchx.interpreters.partial_eval.LambdaBinding is deprecated.",
    None,
  ),
  "ParamsUpdater": (
    "openarchx.interpreters.partial_eval.ParamsUpdater is deprecated.",
    None,
  ),
  "PartialEvalCustomResult": (
    "openarchx.interpreters.partial_eval.PartialEvalCustomResult is deprecated.",
    None,
  ),
  "PartialEvalCustomRule": (
    "openarchx.interpreters.partial_eval.PartialEvalCustomRule is deprecated.",
    None,
  ),
  "ResAvalUpdater": (
    "openarchx.interpreters.partial_eval.ResAvalUpdater is deprecated.",
    None,
  ),
  "TracerAsName": (
    "openarchx.interpreters.partial_eval.TracerAsName is deprecated.",
    None,
  ),
  "TracerId": (
    "openarchx.interpreters.partial_eval.TracerId is deprecated.",
    None,
  ),
  "abstract_eval_fun": (
    "openarchx.interpreters.partial_eval.abstract_eval_fun is deprecated.",
    None,
  ),
  "call_param_updaters": (
    "openarchx.interpreters.partial_eval.call_param_updaters is deprecated.",
    None,
  ),
  "call_partial_eval_custom_rule": (
    "openarchx.interpreters.partial_eval.call_partial_eval_custom_rule is deprecated.",
    None,
  ),
  "call_partial_eval_rules": (
    "openarchx.interpreters.partial_eval.call_partial_eval_rules is deprecated.",
    None,
  ),
  "close_openarchxpr": (
    "openarchx.interpreters.partial_eval.close_openarchxpr is deprecated.",
    None,
  ),
  "closed_call_partial_eval_custom_rule": (
    "openarchx.interpreters.partial_eval.closed_call_partial_eval_custom_rule is deprecated.",
    None,
  ),
  "config": (
    "openarchx.interpreters.partial_eval.config is deprecated; use openarchx.config directly.",
    None,
  ),
  "const_fold_rules": (
    "openarchx.interpreters.partial_eval.const_fold_rules is deprecated.",
    None,
  ),
  "convert_constvars_openarchxpr": (
    "openarchx.interpreters.partial_eval.convert_constvars_openarchxpr is deprecated.",
    None,
  ),
  "convert_envvars_to_constvars": (
    "openarchx.interpreters.partial_eval.convert_envvars_to_constvars is deprecated.",
    None,
  ),
  "convert_invars_to_constvars": (
    "openarchx.interpreters.partial_eval.convert_invars_to_constvars is deprecated.",
    None,
  ),
  "custom_staging_rules": (
    "openarchx.interpreters.partial_eval.custom_staging_rules is deprecated.",
    None,
  ),
  "forwarding_rules": (
    "openarchx.interpreters.partial_eval.forwarding_rules is deprecated.",
    None,
  ),
  "has_effects": (
    "openarchx.interpreters.partial_eval.has_effects is deprecated.",
    None,
  ),
  "instantiate_const_at": (
    "openarchx.interpreters.partial_eval.instantiate_const_at is deprecated.",
    None,
  ),
  "make_openarchxpr_effects": (
    "openarchx.interpreters.partial_eval.make_openarchxpr_effects is deprecated.",
    None,
  ),
  "move_binders_to_back": (
    "openarchx.interpreters.partial_eval.move_binders_to_back is deprecated.",
    None,
  ),
  "move_binders_to_front": (
    "openarchx.interpreters.partial_eval.move_binders_to_front is deprecated.",
    None,
  ),
  "new_eqn_recipe": (
    "openarchx.interpreters.partial_eval.new_eqn_recipe is deprecated.",
    None,
  ),
  "partial_eval_openarchxpr_custom": (
    "openarchx.interpreters.partial_eval.partial_eval_openarchxpr_custom is deprecated.",
    None,
  ),
  "partial_eval_openarchxpr_custom_rule_not_implemented": (
    "openarchx.interpreters.partial_eval.partial_eval_openarchxpr_custom_rule_not_implemented is deprecated.",
    None,
  ),
  "partial_eval_openarchxpr_nounits": (
    "openarchx.interpreters.partial_eval.partial_eval_openarchxpr_nounits is deprecated.",
    None,
  ),
  "partial_eval_wrapper_nounits": (
    "openarchx.interpreters.partial_eval.partial_eval_wrapper_nounits is deprecated.",
    None,
  ),
  "partition_pvals": (
    "openarchx.interpreters.partial_eval.partition_pvals is deprecated.",
    None,
  ),
  "recipe_to_eqn": (
    "openarchx.interpreters.partial_eval.recipe_to_eqn is deprecated.",
    None,
  ),
  "trace_to_subjaxpr_nounits": (
    "openarchx.interpreters.partial_eval.trace_to_subjaxpr_nounits is deprecated.",
    None,
  ),
  "trace_to_subjaxpr_nounits_fwd": (
    "openarchx.interpreters.partial_eval.trace_to_subjaxpr_nounits_fwd is deprecated.",
    None,
  ),
  "tracers_to_openarchxpr": (
    "openarchx.interpreters.partial_eval.tracers_to_openarchxpr is deprecated.",
    None,
  ),
}

from openarchx._src.deprecations import deprecation_getattr as _deprecation_getattr
__getattr__ = _deprecation_getattr(__name__, _deprecations)
del _deprecation_getattr
