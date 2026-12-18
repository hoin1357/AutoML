"""Inactive app-authored candidate selection for an accepted private dev plan.

Only a separate trusted metadata permit can call the role. The recipe has
explicit families and parameters, no custom code or fit authority.
"""
from dataclasses import dataclass
from typing import Annotated, Callable, Literal

from pydantic import Field, model_validator

from .broker.context import RoleContext
from .broker.injection_guard import validate_output
from .broker.release import canonical_json, digest
from .broker.transport import send_attempt
from .contracts.common import Contract, canonical_sha256
from .model_lab.candidates.bundle import source_sha256
from .model_lab.fixed_development_multiclass import FixedDevelopmentCandidates
from .model_lab.kitchen import validate_candidate
from .studio_intake_custody import FrozenIntakeCustody
from .studio_predefined_development_plan import PredefinedPlan
from .studio_research_selector import DispatchResult, _parse, _provider_object


class FixedMulticlassRecipe(Contract):
    estimator: Literal["linear_regularized", "hist_gbdt"]
    training_objective: Literal["logloss"]
    preprocessing: Literal["raw", "standardize"]
    seed: Annotated[int, Field(ge=0, le=2**31-1)]
    max_iter: Annotated[int, Field(ge=20, le=500)]
    logistic_c: Annotated[float, Field(ge=0.01, le=100)] | None
    learning_rate: Annotated[float, Field(ge=0.01, le=1)] | None
    max_leaf_nodes: Annotated[int, Field(ge=3, le=64)] | None
    min_samples_leaf: Annotated[int, Field(ge=1, le=128)] | None
    l2_regularization: Annotated[float, Field(ge=0, le=20)] | None

    @model_validator(mode="after")
    def explicit_method_fields(self):
        tree = self.estimator == "hist_gbdt"
        tree_args = (self.learning_rate,self.max_leaf_nodes,self.min_samples_leaf,self.l2_regularization)
        if (tree and (self.logistic_c is not None or any(x is None for x in tree_args) or self.max_iter>200)
                or not tree and (self.logistic_c is None or any(x is not None for x in tree_args))):
            raise ValueError("fixed_candidate_explicit_parameters")
        return self


class FixedCandidateEnvelope(Contract):
    action: Literal["design", "hold"]
    recipes: list[FixedMulticlassRecipe] | None = Field(min_length=1, max_length=4)
    timeout_seconds: Annotated[int, Field(ge=5, le=60)] | None
    reason: str = Field(min_length=1, max_length=500)

    @model_validator(mode="after")
    def permitted_bundle(self):
        if self.action == "design":
            if self.recipes is None or self.timeout_seconds is None or len(self.recipes)*self.timeout_seconds>120:
                raise ValueError("fixed_candidate_budget_mismatch")
        elif self.recipes is not None or self.timeout_seconds is not None:
            raise ValueError("fixed_candidate_hold_contains_recipe")
        return self


@dataclass(frozen=True)
class FixedCandidateRoleCapability:
    # Trusted local scope, not supplied by a prior model envelope or HTTP caller.
    verified_plan_sha256: str
    current_verified_plan_sha256: Callable[[], str | None]
    consume_one_candidate_turn: Callable[[str], bool]


@dataclass(frozen=True)
class CompiledCandidateRole:
    exact_role_sha256: str
    plan_sha256: str
    sha256_of_choices: str
    choices: FixedDevelopmentCandidates
    sources: tuple[str, ...]


_INSTRUCTION = (
    "Choose candidate classifiers and their explicit parameters for this already accepted development plan, or hold. "
    "Keep the given task, target, ordered feature set, metric and partition. No access to data is granted. "
    "Use only the supplied numeric, finite-input recipes and logloss training objective. Choose seeds, "
    "preprocessing, all applicable parameters and one bounded timeout explicitly. For linear_regularized set "
    "logistic_c and set tree parameters to null. For hist_gbdt set all tree parameters, use at most 200 "
    "iterations and set logistic_c to null. Recipes are tried in the order returned, not ranked. Do not claim performance, fit, "
    "or change the validation plan. Hold with null recipes and timeout if evidence is inadequate."
)


def _compile(recipe):
    params = {"max_iter":recipe.max_iter}
    if recipe.estimator=="linear_regularized":
        params["C"]=recipe.logistic_c
    else:
        params.update(learning_rate=recipe.learning_rate,max_leaf_nodes=recipe.max_leaf_nodes,
            min_samples_leaf=recipe.min_samples_leaf,l2_regularization=recipe.l2_regularization)
    source = f"""from mlkit import NumericPreprocessor, fit_estimator, make_standard_estimator, predict_estimator

def fit(train_df, target_col, context):
    features = train_df.drop(columns=[target_col])
    preprocessor = NumericPreprocessor(scale={recipe.preprocessing=="standardize"!r}, impute='none', missing_indicators=False)
    estimator = make_standard_estimator({recipe.estimator!r}, task='multiclass', objective={recipe.training_objective!r}, seed={recipe.seed!r}, params={params!r})
    fit_estimator(estimator, preprocessor.fit_transform(features), train_df[target_col], task='multiclass')
    return preprocessor, estimator

def predict(eval_df, model_state, context):
    preprocessor, estimator = model_state
    return predict_estimator(estimator, preprocessor.transform(eval_df), task='multiclass', classes=context['classes'])
"""
    validate_candidate(source)
    return source


def propose_fixed_development_candidates(session, capability, proposal, *, custody):
    """A real app role if wired; no default or role delegation authority here."""
    if (type(capability) is not FixedCandidateRoleCapability or type(proposal) is not dict
            or type(custody) is not FrozenIntakeCustody or proposal.get("status")!="proposed"
            or proposal.get("evaluation_scope")!="publisher_defined_development_only"
            or proposal.get("execution_authority") is not False
            or proposal.get("intake_pins_sha256")!=custody.pins_sha256):
        return {"status":"unavailable"}
    pin=canonical_sha256({k:v for k,v in proposal.items() if k!="proposal_sha256"})
    if pin!=capability.verified_plan_sha256 or pin!=proposal.get("proposal_sha256"):
        return {"status":"unavailable"}
    plan=PredefinedPlan.model_validate(proposal.get("plan"))
    if plan.task!="multiclass" or not {*plan.features,plan.target}<=set(custody.visible_columns):
        return {"status":"unavailable"}

    def active():
        return custody.current() and capability.current_verified_plan_sha256()==pin

    if not active():
        return {"status":"unavailable"}
    catalog={"accepted_plan":plan.model_dump(mode="json"), "scope":"publisher_defined_development_only",
             "input_type":"finite_numeric", "training_objectives":["logloss"],
             "estimator_options":["linear_regularized","hist_gbdt"], "preprocessing_options":["raw","standardize"],
             "maximum_candidates":4,"maximum_total_seconds":120}
    validate_output(catalog,_INSTRUCTION)
    schema=_provider_object(FixedCandidateEnvelope)
    ctx=RoleContext((("system",_INSTRUCTION),("user",canonical_json(catalog))),
        "fixed_development_candidate_selection",FixedCandidateEnvelope.__name__,canonical_json(schema))
    if capability.consume_one_candidate_turn(pin) is not True or not active():
        return {"status":"unavailable"}
    response=send_attempt(session,ctx)
    parsed=_parse(response,FixedCandidateEnvelope,schema,_INSTRUCTION)
    if not active():
        return {"status":"rejected","reason":"fixed_candidate_scope_changed"}
    if isinstance(parsed,DispatchResult):
        return {"status":"rejected","reason":parsed.reason_code}
    if parsed.action=="hold":
        return {"status":"held","reason":parsed.reason,"execution_authority":False}
    sources=tuple(_compile(item) for item in parsed.recipes)
    pins=tuple(source_sha256(source) for source in sources)
    if len(set(pins))!=len(pins):
        return {"status":"rejected","reason":"fixed_candidate_duplicate"}
    exact_role=digest([ctx.messages,ctx.schema_json,response.output])
    choice=canonical_sha256({"kind":"fixed-development-candidate-choice.v1","plan_sha256":pin,
        "exact_role_sha256":exact_role,"ordered_specs":[item.model_dump(mode="json") for item in parsed.recipes],
        "candidate_sha256s":pins,"timeout_seconds":parsed.timeout_seconds})
    compiled=CompiledCandidateRole(exact_role,pin,choice,FixedDevelopmentCandidates(
        candidate_choice_sha256=choice,candidate_sha256s=pins,timeout_seconds=parsed.timeout_seconds),sources)
    return {"status":"designed","execution_authority":False,"receipt":compiled}
