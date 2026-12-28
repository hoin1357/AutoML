"""Isolated in-process Studio API for a *synthetic Search-only* composition.

Not imported by the native Studio, not an evaluator endpoint, and never served by
an entry point. The fixture owner pre-provisions the private synthetic source,
ledger, host pins, role doubles and explicit inner design outside HTTP. A client
can start that one configuration once and inspect only redacted Search status.
There is no source upload/URL, model/decision submission, freeze, claim, final,
report or prediction route. No fallback to any provider or native authority.
"""
from dataclasses import dataclass
from math import isfinite
from threading import Lock

from fastapi import FastAPI, Request
from starlette.concurrency import run_in_threadpool
from starlette.responses import JSONResponse

from harness import _llm_json
from harness.broker.bundle_fixture_planning_transport import BundleFixturePlanningError
from harness.model_lab.declarative_bundle_custody import prepare_bundle_custody
from harness.model_lab.declarative_dev import pre_design_capabilities, training_objectives
from harness.model_lab.design_package import (build_design_package, build_execution_contract,
                                             execution_contract_to_referee_recipe)
from harness.service_ontology.catalog import ServiceOntology


PATH = '/fixture-api/synthetic-bundle/search'
_MODE = 'synthetic_bundle_search_only'


@dataclass(frozen=True, repr=False)
class BundleFixtureInnerDesign:
    """Predeclared synthetic design documents. Host fills technical facts only.

    No experiment, feature, objective, or split choice is made in this class.
    The explicit design is a fixture input, not consultation/ontology LLM proof.
    """
    ontology_json: bytes
    agreement_json: bytes
    inner_settings_json: bytes

    def __post_init__(self):
        if not all(type(raw) is bytes and 0 < len(raw) <= 512_000 for raw in
                   (self.ontology_json, self.agreement_json, self.inner_settings_json)):
            raise ValueError('bundle_fixture_inner_design')
        self._documents()  # reject malformed predeclared settings before planning/reservation

    def _documents(self):
        docs = [_llm_json.loads(raw) for raw in
                (self.ontology_json, self.agreement_json, self.inner_settings_json)]
        ontology, agreement, settings = docs
        if not all(type(doc) is dict for doc in docs):
            raise ValueError('bundle_fixture_inner_design')
        inventory = ontology.get('inventory')
        required = {'task', 'target_col', 'target_source', 'feature_cols', 'row_id_col', 'group_col',
                    'split_mode', 'n_splits', 'confirmation_fraction', 'screen_fold_ids', 'objective_spec', 'seed'}
        if (not isinstance(inventory, list) or len(inventory) != 1 or type(inventory[0]) is not dict
                or inventory[0].get('status') != 'documented'
                or set(inventory[0]) & {'sha256','rows'}
                or settings.keys() & {'holdout_sha256','holdout_identity_sha256'} or not required <= settings.keys()):
            raise ValueError('bundle_fixture_inner_design')
        return ontology, agreement, settings

    def compile(self, *, release, binding):
        ontology, agreement, settings = self._documents()
        inventory = ontology['inventory']
        if inventory[0]['table_id'] != binding.derived_descriptor.table_id:
            raise ValueError('bundle_fixture_inner_design')
        inventory[0].update(status='profiled', sha256=release.commitment.development_sha256,
                            rows=release.development_rows)
        package = build_design_package(ontology=ServiceOntology.model_validate(ontology),
                                       design_agreement=agreement)
        contract = build_execution_contract(package, {**settings, 'holdout_sha256':release.holdout_sha256})
        return package, contract, execution_contract_to_referee_recipe(contract)


def _measurement(summary):
    # No object dump to HTTP. Never surface provider/role diagnostics, receipts,
    # feature names, IDs, source files, the role's prose, examples or model bytes.
    if (summary.get('fixture_only') is not True or summary.get('official_evaluation') is not False
            or summary.get('provider_verified') is not False or summary.get('usage_accounting') != 'unknown'
            or summary.get('saved_model') is not False):
        raise ValueError('bundle_fixture_search_only')
    status = summary['status']
    if status == 'fixture_research_deferred':
        return {'status':'deferred', 'stage':'search'}
    if status != 'fixture_search_measured':
        raise ValueError('bundle_fixture_no_measurement')
    rows, folds, score = summary['search_rows'], summary['fold_count'], summary['mean_score']
    metric, loss, eid = (summary[k] for k in ('metric_id','training_objective','estimator_id'))
    allowed = pre_design_capabilities()['supported_metrics_by_task']
    if (not all(type(v) is str for v in (metric,loss,eid))
            or not any(metric in names and loss in training_objectives(task,eid) for task,names in allowed.items())
            or type(rows) is not int or rows < 1
            or type(folds) is not int or folds < 1 or type(score) not in (float,int) or not isfinite(score)):
        raise ValueError('bundle_fixture_invalid_measurement')
    return {'status':'search_measured', 'stage':'search', 'search_rows':rows, 'fold_count':folds,
            'metric_id':metric, 'training_objective':loss, 'mean_score':score}


def create_synthetic_bundle_fixture_app(*, planning_session, pins, expected_pins_sha256,
                                        planning_exchange, search_exchange, inner_design,
                                        intake_ledger, private_fixture_dir, member_aliases, ignored_members=()):
    """Mount an isolated test fixture; every private dependency is host supplied."""
    from harness.bundle_fixture_authority import BundleFixtureHostSession
    from harness.bundle_fixture_worker import run_bundle_fixture_search
    from harness.model_lab.app_bundle_fixture_process import SyntheticBundleFixtureSession

    if (type(inner_design) is not BundleFixtureInnerDesign or not callable(planning_exchange)
            or not callable(search_exchange) or pins.intake_store_id != intake_ledger.store_id):
        raise ValueError('bundle_fixture_configuration')
    aliases = {k:tuple(v) for k,v in member_aliases.items()}
    ignored = tuple(ignored_members)
    host = BundleFixtureHostSession(pins=pins, expected_pins_sha256=expected_pins_sha256,
                                    planning_session=planning_session)
    app = FastAPI(docs_url=None, redoc_url=None, openapi_url=None)
    lock = Lock()
    state = {'status':'ready', 'stage':'not_started'}

    def publish(status, stage, **measured):
        with lock:
            state.clear()
            state.update(status=status, stage=stage, **measured)

    def view(code=200):
        with lock:
            result = {'mode':_MODE, 'synthetic_only':True, 'official_evaluation':False,
                      'provider_verified':False, 'usage_accounting':'unknown', 'counts_toward_100':False, **state}
        return JSONResponse(result, status_code=code, headers={'Cache-Control':'no-store'})

    def run():
        stage = 'planning'
        try:
            binding = planning_session.run(planning_exchange)
            stage = 'source_intake'
            publish('running',stage)
            custody = prepare_bundle_custody(source=planning_session.source, binding=binding,
                expected_binding_sha256=binding.binding_sha256, member_aliases=aliases, ignored_members=ignored)
            permit = host.prepare_intake(custody=custody, expected_binding_sha256=binding.binding_sha256,
                                         expected_custody_sha256=custody.custody_sha256)
            evaluator = SyntheticBundleFixtureSession(intake_permit=permit, custody=custody,
                expected_custody_sha256=custody.custody_sha256,
                intake_ledger=intake_ledger, pinned_store_id=pins.intake_store_id, private_fixture_dir=private_fixture_dir,
                deadline_monotonic=planning_session.deadline_monotonic, cancelled=lambda: _stopped(planning_session))
            release = evaluator.acquire()
            stage = 'development_registration'
            publish('running',stage)
            authority = host.issue(evaluator_session=evaluator, release=release,
                                   expected_binding_sha256=binding.binding_sha256,
                                   expected_custody_sha256=custody.custody_sha256)
            package, contract, recipe = inner_design.compile(release=release, binding=binding)
            stage = 'search'
            publish('running',stage)
            result = run_bundle_fixture_search(host_session=host, planning_session=planning_session,
                evaluator_session=evaluator, authority=authority, release=release, package=package, contract=contract,
                recipe_document=recipe, exchange=search_exchange)
            publish(**_measurement(result.public_summary()))
            return view()
        except BundleFixturePlanningError as exc:
            if stage == 'planning' and exc.code == 'bundle_fixture_deferred':
                publish('deferred',stage)
                return view()
        except Exception:
            pass  # fixed public category and stage only; never print exception/body/driver text
        publish('blocked',stage)
        return view(409)

    @app.get(PATH)
    def status():
        return view()

    @app.post(PATH)
    async def start(request:Request):
        # Reject rather than silently accepting user-supplied recipes/data/auth.
        if request.scope['query_string'] or 'origin' in request.headers:
            return view(400)
        async for part in request.stream():
            if part:
                return view(400)
        with lock:
            fresh = state['status']=='ready'
            if fresh:
                state.update(status='running',stage='planning')
        if not fresh:
            return view(409)
        return await run_in_threadpool(run)

    return app


def _stopped(session):
    try:
        session.check_live()
        return False
    except BundleFixturePlanningError:
        return True
