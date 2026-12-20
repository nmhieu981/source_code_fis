"""End-to-end documented experimental model; NOT exact Adaptive/FWADAM+ parity."""
from copy import deepcopy
from datetime import timedelta
import json
from pathlib import Path
from uuid import uuid4
from time import perf_counter
from collections import Counter
import numpy as np
from .data import parse_timestamp
from .preprocessing import rgb_to_gray
from .types import PredictionResult
from .variant_config import validate_variant_config, THESIS_VARIANT_NAME, FWADAM_VARIANT_NAME, FOUR_POINT_VARIANT_NAME, FCM_ABCD_VARIANT_NAME, FCM_SIGNED_VARIANT_NAME, CHAPTER2_VARIANT_NAME
from .variant_config import PFS_VARIANT_NAME
from .variant_rules import VariantRule, histogram_rules, review_rules, variant_firing
from .variant_training import pack_parameters, unpack_parameters, infer, loss_gradient, BoxMomentOptimizer


class VariantModel:
    def __init__(self, config):
        self.config = validate_variant_config(config)
        self.rng = np.random.default_rng(self.config['project']['seed'])
        self.rules = []
        self.picture = self.config['project']['variant_name'] == PFS_VARIANT_NAME
        self.chapter2 = self.picture or self.config['project']['variant_name'] == CHAPTER2_VARIANT_NAME
        self.four_point = self.chapter2 or self.config['project']['variant_name'] in (FOUR_POINT_VARIANT_NAME, FCM_ABCD_VARIANT_NAME, FCM_SIGNED_VARIANT_NAME)
        self.signed_fcm = (self.config['variant']['policies']['hod'] == 'signed_eq2_2_divide_255_before_fcm'
                           if self.chapter2 else self.config['project']['variant_name'] == FCM_SIGNED_VARIANT_NAME)
        self.boundary_count = 4 if self.four_point else 3
        self.uses_fwadam = self.config['project']['variant_name'] in (FWADAM_VARIANT_NAME,FOUR_POINT_VARIANT_NAME,FCM_ABCD_VARIANT_NAME,FCM_SIGNED_VARIANT_NAME)
        self.integrated = self.config['project']['variant_name'] in (THESIS_VARIANT_NAME,FWADAM_VARIANT_NAME)
        self.bias = 1. if self.integrated or self.four_point else 0.9
        self.gamma = .5 if self.integrated or self.four_point else 0.05
        self.integration_usage = {}
        self.integration_details = []
        self.sample_windows = []
        self.training_target_indices = None
        self.next_id = 1
        self.rulebase_version = 0
        self.lineage = []
        self.training_history = []
        self.observations = []  # Only the last two normalized images, bounded RAM.
        self.training_frames = []  # Metadata and hashes, never all image arrays.
        self.training_cutoff = None
        self.gaussian_state = {}
        self.last_fcm_memberships = np.empty((0,0,0))
        self.last_labels = np.empty((0,0), dtype=np.int32)
        self.optimizer = None
        self.observed_count = 0
        self.trained = False
        self.provenance = {}
        self.selection_summary = {}
        self.rule_history = []
        self.fit_timings = {}

    def _new_optimizer(self):
        if self.chapter2:
            from .thesis_chapter2 import ThesisAdam
            return ThesisAdam(len(self.parameters),self.config['training'])
        if self.uses_fwadam:
            from .optimization.fwadam_runtime import coefficient_optimizer
            return coefficient_optimizer(len(self.parameters),self.config['training'],self.config['fwadam'],boundary_count=self.boundary_count)
        return BoxMomentOptimizer(len(self.parameters),self.config['training'])

    @property
    def parameters(self):
        if self.picture:
            if not self.trained:
                raise ValueError('PFS parameters require a trained model')
            return self.picture_state.values
        if not self.rules:
            raise ValueError('no rules; observe at least two frames or fit first')
        return pack_parameters(self.rules, self.bias, self.gamma)

    def set_parameters(self, parameters):
        if self.picture:
            raise ValueError('PFS uses named tensors, not the V9 vector')
        beta,h,hp,gamma = unpack_parameters(parameters, len(self.rules),self.boundary_count)
        upper = self.config['training'].get('defuzzifier_upper',1.)
        if np.any((beta <= 0)|(beta > 1)) or not 0 <= gamma <= 1 or np.any((h <= 0)|(h > upper)) or np.any((hp <= 0)|(hp > upper)):
            raise ValueError('coefficients outside feasible boxes')
        for j, rule in enumerate(self.rules):
            rule.beta, rule.h, rule.h_prime = float(beta[j]), h[j].copy(), hp[j].copy()
        self.bias, self.gamma = float(beta[-1]), gamma

    @staticmethod
    def _decode(sample):
        frame, rgb = sample
        if frame.timestamp.tzinfo is None or frame.timestamp.utcoffset() is None:
            raise ValueError('observation timestamp requires timezone')
        rgb = np.asarray(rgb)
        if rgb.dtype != np.uint8 or rgb.shape != (frame.height,frame.width,3):
            raise ValueError('observations require declared HxWx3 RGB uint8 arrays')
        return frame, rgb_to_gray(rgb)/255

    def _ingest(self, image, metadata, *, adapt=True):
        image = np.asarray(image, dtype=np.float64)
        if image.ndim != 2 or not image.size or not np.isfinite(image).all() or np.any((image < 0) | (image > 1)):
            raise ValueError('observed/feedback image must be finite normalized [0,1]')
        timestamp = parse_timestamp(metadata['timestamp'])
        if self.observations:
            previous_image, previous_meta = self.observations[-1]
            if image.shape != previous_image.shape or metadata['region'] != previous_meta['region']:
                raise ValueError('shape and region must stay constant')
            delta = (timestamp-parse_timestamp(previous_meta['timestamp'])).total_seconds()
            if delta != self.config['data']['interval_seconds']:
                raise ValueError('observations must advance exactly one declared interval')
        self.observed_count += 1
        self.observations.append((image.copy(), deepcopy(metadata)))
        self.observations = self.observations[-2:]
        # Chapter 2 Fig2.1: testing data enters a fixed rulebase.
        frozen = self.chapter2 and self.trained
        if adapt and not frozen and len(self.observations) == 2 and (not self.rules or (self.observed_count-2) % self.config['rules']['adapt_every'] == 0):
            previous = self.observations[0][0]
            self.update_rules(previous, image, metadata['image_id'])
        return self.rulebase_version

    def observe(self, sample):
        frame, image = self._decode(sample)
        return self._ingest(image, dict(image_id=frame.image_id, timestamp=frame.timestamp.isoformat(),
            region=frame.region, sha256=frame.sha256, path=str(frame.path), kind='observed'))

    def update_rules(self, previous, current, source_image):
        if self.picture and self.trained:
            raise ValueError('PFS rulebase is frozen after training')
        started = perf_counter()
        before = len(self.rules)
        previous,current = np.asarray(previous,dtype=np.float64),np.asarray(current,dtype=np.float64)
        if previous.ndim != 2 or previous.shape != current.shape or not previous.size or not source_image or any(not np.isfinite(im).all() or np.any((im < 0)|(im > 1)) for im in (previous,current)):
            raise ValueError('rule update requires matching finite normalized images and a source ID')
        if self.four_point:
            from . import four_point_rules as kernels
            from .thesis_integrated import pair_features
            if len(self.observations) != 2:
                raise ValueError('ABCD rule update needs observed timestamps')
            if self.chapter2 or self.config['project']['variant_name'] in (FCM_ABCD_VARIANT_NAME,FCM_SIGNED_VARIANT_NAME):
                # V6 keeps raw 0..255 FCM input; V7 follows example Step2.1 p.46 in [0,1].
                raw = 255. if self.signed_fcm and not self.chapter2 else 1.
                candidates,self.next_id,self.last_labels,diagnostic,self.last_fcm_memberships = kernels.fcm_rules(
                    current*raw,self._hod(previous,current)*raw,source_image,self.config,self.next_id,self.rng)
                self.integration_details.append(dict(source_image=source_image,**diagnostic))
            else:
                x,hod,weights,self.gaussian_state = pair_features(previous,current,
                    self.observations[0][1],self.observations[1][1],self.config['rules'],self.integration_usage)
                candidates,self.next_id,self.last_labels,traces = kernels.histogram_rules(
                    x,hod,weights,source_image,self.config,self.next_id)
                self.integration_details.append(dict(source_image=source_image,stage='user_abcd_histogram',rules=traces))
            if self.chapter2:
                # Step3 p.50: rules of every image join the rulebase; Chapter 2 has no review.
                # The cap is a resource guard only: oldest rules leave first.
                self.rules = self.rules+candidates
                events = [dict(action='add',result=r.rule_id,source_image=source_image) for r in candidates]
                excess = len(self.rules)-self.config['rules']['max_rules']
                if excess > 0:
                    events += [dict(action='evict_fifo_cap',old=r.rule_id) for r in self.rules[:excess]]
                    self.rules = self.rules[excess:]
            else:
                self.rules,self.next_id,events = review_rules(self.rules,candidates,self.config,self.next_id,
                                                             domain_builder=kernels.domain)
        elif self.integrated:
            from . import thesis_integrated as kernels
            if len(self.observations) != 2:
                raise ValueError('integrated rule update needs previous/current timestamp metadata')
            x,hod,weights,self.gaussian_state = kernels.pair_features(previous,current,
                self.observations[0][1],self.observations[1][1],self.config['rules'],self.integration_usage)
            initial = self.observed_count-1 <= self.config['thesis_integration']['initial_fcm_pairs'] and not self.trained
            candidates = []
            if initial:
                candidates,self.next_id,details = kernels.initial_fcm_rules(x,hod,source_image,
                    self.config,self.next_id,self.rng,self.integration_usage)
                self.last_labels = details.pop('labels',np.zeros_like(x,dtype=np.int32))
                self.integration_details.append(dict(source_image=source_image,stage='initial_per_image_fcm',**details))
            if not candidates:
                candidates,self.next_id,self.last_labels = kernels.histogram_rules(x,hod,weights,source_image,
                    self.config,self.next_id,self.integration_usage)
            if not candidates and not self.rules:
                raise ValueError('no nondegenerate source rule can be built; inspect data and integration policies')
            if initial and candidates:
                # Collect initial per-image rules without resetting existing coefficients.
                self.rules.extend(candidates)
                events = [dict(action='add',result=r.rule_id,source_image=source_image,stage='initial_fcm_collection') for r in candidates]
                if len(self.rules) > self.config['rules']['max_rules']:
                    raise ValueError('max_rules is smaller than initial FCM collection; increase explicit cap')
            else:
                self.rules,self.next_id,events = review_rules(self.rules,candidates,self.config,self.next_id,
                    domain_builder=kernels.domain,certification=self.config['thesis_integration'],arithmetic=True)
                self.integration_usage['certified_review_pairs'] = self.integration_usage.get('certified_review_pairs',0)+sum(e.get('volume_certified',False) for e in events)
                self.integration_usage['uncertified_review_pairs_kept'] = self.integration_usage.get('uncertified_review_pairs_kept',0)+sum(e['action']=='keep_both_uncertified' for e in events)
        else:
            candidates,self.next_id,self.gaussian_state,self.last_labels = histogram_rules(
                previous,current,source_image,self.config['rules'],self.next_id)
            self.rules,self.next_id,events = review_rules(self.rules,candidates,self.config,self.next_id)
        self.rulebase_version += 1
        self.lineage.extend(dict(event, version=self.rulebase_version) for event in events)
        counts = Counter(e['action'] for e in events)
        self.rule_history.append(dict(version=self.rulebase_version,source_image=source_image,
            rules_before=before,candidates=len(candidates),rules_after=len(self.rules),
            added=counts['add'],merged=counts['merge'],dropped_old=counts['drop_old'],
            dropped_new=counts['drop_new'],evicted=counts['evict_fifo_cap'] if self.picture else counts['evict_support_cap'],
            rule_update_seconds=perf_counter()-started))
        if self.optimizer is not None:
            self.optimizer = self._new_optimizer()
            self.lineage.append(dict(action='optimizer_reset_after_rule_adaptation', version=self.rulebase_version))
        return self.rulebase_version

    def fit(self, observed_frames, *, training_cutoff, progress=None):
        if training_cutoff.tzinfo is None or training_cutoff.utcoffset() is None:
            raise ValueError('training_cutoff requires timezone')
        if callable(observed_frames):
            source = observed_frames
        else:
            if iter(observed_frames) is observed_frames:
                raise ValueError('streaming training requires an iterator factory, not a one-shot generator')
            source = lambda: iter(observed_frames)
        self.__init__(self.config)
        structure_started = perf_counter()
        # Build structure from observed TRAINING images only. Coefficients learn
        # afterward on this fixed rulebase; no validation/test labels are used.
        for sample in source():
            frame = sample[0]
            if frame.timestamp > training_cutoff:
                raise ValueError('training source yielded a frame beyond training_cutoff')
            self.observe(sample)
            self.training_frames.append(dict(image_id=frame.image_id, timestamp=frame.timestamp.isoformat(), sha256=frame.sha256))
            if progress and len(self.training_frames) % (10 if self.integrated else 100) == 0:
                progress(dict(stage='rule_structure',frames_seen=len(self.training_frames),rule_count=len(self.rules)))
        if len(self.training_frames) < 3:
            raise ValueError('at least three observed frames required to train previous/current -> next')
        self.training_cutoff = parse_timestamp(self.training_frames[-1]['timestamp'])
        self.fit_timings['structure_seconds_including_io'] = perf_counter()-structure_started
        if self.picture:
            from .picture_training import fit_picture
            return fit_picture(self,source,training_cutoff,progress)
        if self.chapter2:
            return self._fit_chapter2(source,training_cutoff,progress)
        if self.integrated:
            from dataclasses import asdict
            from .paper_sampling import thesis_example_windows
            settings = self.config['thesis_integration']
            size = settings['sample_window_size']
            stride = int(size*(1-settings['sample_overlap_ratio']))
            count = len(self.training_frames)
            if count < size:
                raise ValueError('training split is smaller than the configured source sample window')
            usable = count-(count-size)%stride
            windows = thesis_example_windows(usable,size,settings['sample_overlap_ratio'])
            self.sample_windows = [asdict(w) for w in windows]
            self.training_target_indices = {w.training_indices[j] for w in windows for j in range(2,len(w.training_indices))}
            self.integration_usage['paper_sampling.thesis_example_windows'] = 1
            self.integration_details.append(dict(stage='training_sample_schedule',total_frames=count,
                usable_frames=usable,dropped_tail_frames=count-usable,
                tail_policy=settings['sample_tail_policy'],validation_overlaps_training=True,
                note='windows select coefficient-learning causal triples within global chronological train split'))
        coefficient_started = perf_counter()
        self.optimizer = self._new_optimizer()
        best_score, best_state, stale = np.inf, None, 0
        cfg = self.config['training']
        for epoch in range(1,cfg['epochs']+1):
            window, epoch_rows, seen = [], [], []
            for sample in source():
                frame, image = self._decode(sample)
                if frame.timestamp > training_cutoff:
                    raise ValueError('training source yielded a future frame')
                seen.append((frame.image_id, frame.timestamp.isoformat(), frame.sha256))
                expected = self.training_frames[len(seen)-1] if len(seen) <= len(self.training_frames) else None
                if expected is None or seen[-1] != (expected['image_id'],expected['timestamp'],expected['sha256']):
                    raise ValueError('training source changed between passes')
                window.append((frame,image))
                if len(window) < 3:
                    continue
                if self.training_target_indices is not None and len(seen)-1 not in self.training_target_indices:
                    window = window[-2:]
                    continue
                previous,current,target = (x[1] for x in window[-3:])
                count = min(current.size,cfg['max_pixels_per_pair'])
                indices = np.sort(self.rng.choice(current.size,count,replace=False)) if count < current.size else np.arange(current.size)
                x = current.ravel()[indices]
                hod = self._hod(previous,current).ravel()[indices]
                y = target.ravel()[indices]
                firing = self._firing(x,hod)
                boundaries = np.array([r.parameters for r in self.rules])
                objective = lambda p: loss_gradient(p,boundaries,x,firing,y)
                if self.uses_fwadam:
                    # [27] Eq20 / thesis3.19 is sqrt(SSE), not standard RMSE.
                    # Reuse analytic derivatives with the exact sqrt(n) factor.
                    def literal_objective(p):
                        value,gradient = loss_gradient(p,boundaries,x,firing,y)
                        return value*np.sqrt(count),gradient*np.sqrt(count)
                    updated,row = self.optimizer.step(self.parameters,literal_objective)
                    row.update(rmse_before=row['objective_before']/np.sqrt(count),
                               rmse_after=row['objective_after']/np.sqrt(count),
                               training_loss='sqrt_sse',active_parameter_scope='shared_beta_h_hprime_gamma_alpha_frozen')
                else:
                    updated, row = self.optimizer.step(self.parameters,objective)
                self.set_parameters(updated)
                row.update(epoch=epoch, input_image=window[-2][0].image_id,
                    target_image=window[-1][0].image_id, sampled_pixels=count, rule_count=len(self.rules))
                epoch_rows.append(row)
                window = window[-2:]
            if len(seen) != len(self.training_frames):
                raise ValueError('training source exhausted or changed between passes')
            self.training_history.extend(epoch_rows)
            score = float(np.mean([r['rmse_after'] for r in epoch_rows]))
            if progress:
                progress(dict(epoch=epoch, mean_post_update_batch_rmse=score, rule_count=len(self.rules)))
            if score < best_score-cfg['min_improvement']:
                best_score,stale = score,0
                best_state = (self.parameters.copy(),deepcopy(self.optimizer))
                self.selection_summary = dict(selected_epoch=epoch,score=score,definition='mean_post_update_sampled_batch_rmse_on_training_only')
            else:
                stale += 1
            if stale >= cfg['patience']:
                break
        self.set_parameters(best_state[0])
        self.optimizer = best_state[1]
        self.trained = True
        self.fit_timings['coefficient_seconds_including_io'] = perf_counter()-coefficient_started
        return self

    def _training_triples(self, source, training_cutoff):
        """Causal (previous,current,target) triples, revalidated on every pass."""
        window,seen = [],[]
        for sample in source():
            frame,image = self._decode(sample)
            if frame.timestamp > training_cutoff:
                raise ValueError('training source yielded a future frame')
            seen.append((frame.image_id,frame.timestamp.isoformat(),frame.sha256))
            expected = self.training_frames[len(seen)-1] if len(seen) <= len(self.training_frames) else None
            if expected is None or seen[-1] != (expected['image_id'],expected['timestamp'],expected['sha256']):
                raise ValueError('training source changed between passes')
            window.append((frame,image))
            if len(window) == 3:
                yield window[1][0].image_id,window[2][0].image_id,window[0][1],window[1][1],window[2][1]
                window = window[1:]
        if len(seen) != len(self.training_frames):
            raise ValueError('training source exhausted or changed between passes')

    def _fit_chapter2(self, source, training_cutoff, progress):
        """Step5 trains h/h_prime, then Step6 trains alpha; Adam restarts per stage."""
        from . import thesis_chapter2 as chapter2
        started = perf_counter()
        cfg = self.config['training']
        h_mask,alpha_mask = chapter2.coefficient_masks(len(self.rules))
        boundaries = np.array([r.parameters for r in self.rules])
        stages = (('defuzzification_h',h_mask,chapter2.defuzzification_gradient,cfg['epochs']),
                  ('dependency_alpha',alpha_mask,chapter2.dependency_gradient,cfg['alpha_epochs']))
        epoch_offset,summaries = 0,[]
        for stage,mask,objective,epochs in stages:
            self.optimizer = self._new_optimizer()
            best_score,best_parameters,stale,stop,done = np.inf,self.parameters.copy(),0,None,0
            for epoch in range(1,epochs+1):
                rows = []
                for input_id,target_id,previous,current,target in self._training_triples(source,training_cutoff):
                    count = min(current.size,cfg['max_pixels_per_pair'])
                    indices = np.sort(self.rng.choice(current.size,count,replace=False)) if count < current.size else np.arange(current.size)
                    x,hod,y = current.ravel()[indices],self._hod(previous,current).ravel()[indices],target.ravel()[indices]
                    memberships = self._firing(x,hod)
                    before = self.parameters
                    result = objective(before,boundaries,x,memberships,y)
                    gradient = np.where(mask,result[1],0.)
                    updated,change = self.optimizer.step(before,gradient)
                    self.set_parameters(updated)
                    details = chapter2.infer_details(updated,boundaries,x,memberships)
                    rows.append(dict(stage=stage,epoch=epoch_offset+epoch,input_image=input_id,target_image=target_id,
                        sampled_pixels=count,rule_count=len(self.rules),optimizer_step=self.optimizer.t,
                        objective_before=result[0],step_norm=change,defined_pixels=int(details['defined'].sum()),
                        rmse_before=float(np.sqrt(np.mean((chapter2.infer(before,boundaries,x,memberships)-y)**2))),
                        rmse_after=float(np.sqrt(np.mean((details['combined']-y)**2)))))
                    if change < cfg['adam_epsilon']:
                        stop = 'algorithm_2_1_step_norm'
                        break
                self.training_history.extend(rows)
                done = epoch
                score = float(np.mean([r['objective_before'] for r in rows]))
                if progress:
                    progress(dict(epoch=epoch_offset+epoch,mean_post_update_batch_rmse=float(np.mean([r['rmse_after'] for r in rows])),rule_count=len(self.rules)))
                if score < best_score-cfg['min_improvement']:
                    best_score,best_parameters,stale = score,self.parameters.copy(),0
                else:
                    stale += 1
                if stop is None and stale >= cfg['patience']:
                    stop = 'patience'
                if stop is not None:
                    break
            self.set_parameters(best_parameters)
            epoch_offset += done
            summaries.append(dict(stage=stage,epochs_run=done,optimizer_steps=self.optimizer.t,
                stop=stop or 'epoch_cap',score=best_score,definition='mean_pre_update_eq2_17_on_training_only'))
        self.selection_summary = dict(stages=summaries)
        self.trained = True
        self.fit_timings['coefficient_seconds_including_io'] = perf_counter()-started
        return self

    def _hod(self, previous, current):
        difference = np.asarray(current,dtype=np.float64)-np.asarray(previous,dtype=np.float64)
        if self.chapter2:
            # User-selectable preprocessing policy, persisted in checkpoints.
            return difference if self.signed_fcm else np.abs(difference)
        if self.signed_fcm:
            return difference
        return np.abs(difference) if self.integrated or self.four_point else difference

    def _firing(self, amplitude, hod):
        if self.picture:
            raise ValueError('use picture_details with original pixel indices')
        if self.chapter2:
            from .thesis_chapter2 import firing
            return firing(self.rules,amplitude,hod,self.integration_usage)
        if self.four_point:
            from .four_point_rules import firing
            return firing(self.rules,amplitude,hod)
        if self.integrated:
            from .thesis_integrated import firing
            return firing(self.rules,amplitude,hod,self.integration_usage)
        return variant_firing(self.rules,amplitude,hod)

    def picture_details(self, indices):
        """Trace a slice or array of flat original pixel indices on the latest pair."""
        if not self.picture or not self.trained:
            raise ValueError('requires a fitted PFS model')
        from .picture_inference import infer_picture
        previous, current = [obs[0].ravel()[indices] for obs in self.observations]
        bounds = np.array([r.parameters for r in self.rules])
        return infer_picture(*self.picture_state.arguments(bounds, current, self._hod(previous,current), indices))

    def predict_next(self, *, cutoff, protocol='online_observed', horizon=1):
        started = perf_counter()
        usage_before = dict(self.integration_usage)
        if not self.trained or len(self.observations) < 2:
            raise ValueError('fit/load a trained variant model before prediction')
        latest = parse_timestamp(self.observations[-1][1]['timestamp'])
        if cutoff.tzinfo is None or cutoff != latest:
            raise ValueError('cutoff must equal the latest observed/feedback timestamp')
        if self.training_cutoff is not None and cutoff < self.training_cutoff:
            raise ValueError('prediction cutoff precedes trained data')
        previous,current = [x[0] for x in self.observations]
        prediction = np.empty(current.size)
        size = self.config['forecast']['chunk_pixels']
        boundaries = np.array([r.parameters for r in self.rules])
        params = self.parameters
        for start in range(0,current.size,size):
            if self.picture:
                indices = slice(start,start+size)
                prediction[indices] = self.picture_details(indices)['combined']
                continue
            x = current.ravel()[start:start+size]
            hod = self._hod(previous.ravel()[start:start+size],current.ravel()[start:start+size])
            firing = self._firing(x,hod)
            if self.chapter2:
                from .thesis_chapter2 import infer as chapter2_infer
                prediction[start:start+size] = chapter2_infer(params,boundaries,x,firing)
            else:
                prediction[start:start+size] = infer(params,boundaries,x,firing)
        if not np.isfinite(prediction).all():
            raise ValueError('nonfinite forecast')
        return PredictionResult(prediction.reshape(current.shape),1.0,horizon,protocol,cutoff,
            cutoff+timedelta(seconds=self.config['data']['interval_seconds']),self.rulebase_version,
            dict(inference_seconds=perf_counter()-started,rule_count=len(self.rules),origin_cutoff=cutoff.isoformat(),
                variant_name=self.config['project']['variant_name'],
                integration_kernel_usage_delta={k:v-usage_before.get(k,0) for k,v in self.integration_usage.items() if v != usage_before.get(k,0)}))

    def forecast(self, *, cutoff, horizon, protocol):
        if type(horizon) is not int or horizon < 1:
            raise ValueError('horizon must be a positive integer')
        if protocol not in ('online_observed','recursive_predicted'):
            raise ValueError('unknown forecast protocol')
        if protocol == 'online_observed':
            if horizon != 1:
                raise ValueError('online_observed multi-step requires sequential predict->observe; use backtest/run')
            return [self.predict_next(cutoff=cutoff)]
        copy_started = perf_counter()
        model = deepcopy(self)  # Forecast does not alter the live observed model.
        copy_seconds = perf_counter()-copy_started
        origin_cutoff = cutoff.isoformat()
        result = []
        for step in range(1,horizon+1):
            prediction = model.predict_next(cutoff=cutoff,protocol=protocol,horizon=step)
            prediction.diagnostics.update(clone_seconds=copy_seconds if step == 1 else 0.,
                origin_cutoff=origin_cutoff,
                feedback_adaptation_seconds=0.,rules_after_feedback=len(model.rules),
                added=0,merged=0,dropped_old=0,dropped_new=0,evicted=0)
            result.append(prediction)
            if step < horizon:
                latest = model.observations[-1][1]
                metadata = dict(image_id=f'recursive_h{step}',timestamp=prediction.target_timestamp.isoformat(),
                    region=latest['region'],sha256=None,path=None,kind='predicted',
                    feedback_clipped_pixels=int(np.count_nonzero((prediction.image < 0)|(prediction.image > 1))))
                started = perf_counter()
                history_count = len(model.rule_history)
                model._ingest(np.clip(prediction.image,0,1),metadata,adapt=model.config['forecast']['adapt_recursive'])
                prediction.diagnostics.update(feedback_adaptation_seconds=perf_counter()-started,
                    rules_after_feedback=len(model.rules))
                if len(model.rule_history) > history_count:
                    prediction.diagnostics.update({key:model.rule_history[-1][key] for key in
                        ('added','merged','dropped_old','dropped_new','evicted')})
                cutoff = prediction.target_timestamp
        return result

    def save(self, path, *, provenance=None):
        if not self.trained:
            raise ValueError('cannot save an untrained model as trained checkpoint')
        path = Path(path)
        path.parent.mkdir(parents=True,exist_ok=True)
        if provenance is not None:
            self.provenance = deepcopy(provenance)
        metadata = dict(schema_version=1,kind='trained_documented_variant',paper_parity=False,
            config=self.config,training_cutoff=self.training_cutoff.isoformat(),
            observations=[x[1] for x in self.observations],training_frames=self.training_frames,
            rules=[dict(rule_id=r.rule_id,support=r.support,source_image=r.source_image) for r in self.rules],
            next_id=self.next_id,rulebase_version=self.rulebase_version,lineage=self.lineage,
            training_history=self.training_history,gaussian_state=self.gaussian_state,
            rng_state=self.rng.bit_generator.state,
            optimizer_t=self.selection_summary['steps'] if self.picture else self.optimizer.t,
            observed_count=self.observed_count,provenance=self.provenance,selection_summary=self.selection_summary)
        metadata.update(rule_history=self.rule_history,fit_timings=self.fit_timings,
            integration_usage=self.integration_usage,integration_details=self.integration_details,
            sample_windows=self.sample_windows,training_target_indices=None if self.training_target_indices is None else sorted(self.training_target_indices))
        if hasattr(self.optimizer,'extra_state'):
            metadata['optimizer_extra_state'] = self.optimizer.extra_state()
        if self.picture:
            metadata.update(schema_version=2,kind='picture_fuzzy_inference_snapshot')
            arrays = {'picture_'+key:value for key,value in self.parameters.items()}
        else:
            arrays = dict(parameters=self.parameters,optimizer_m=self.optimizer.m,
                          optimizer_v=self.optimizer.v,optimizer_cumulative=self.optimizer.cumulative)
        arrays.update(metadata=np.array(json.dumps(metadata,ensure_ascii=False,allow_nan=False)),
            boundaries=np.array([r.parameters for r in self.rules]),
            previous=self.observations[0][0],current=self.observations[1][0],labels=self.last_labels,
            fcm_memberships=self.last_fcm_memberships)
        arrays.update({f'coordinates_{i}':r.coordinates for i,r in enumerate(self.rules)})
        temporary = path.with_name(f'.cfis-{uuid4().hex[:12]}.tmp')
        with temporary.open('xb') as stream:
            np.savez_compressed(stream,**arrays)
        temporary.replace(path)
        return path

    @classmethod
    def load(cls, path):
        with np.load(path,allow_pickle=False) as data:
            metadata = json.loads(str(data['metadata']))
            picture = metadata.get('config',{}).get('project',{}).get('variant_name') == PFS_VARIANT_NAME
            expected = (2,'picture_fuzzy_inference_snapshot') if picture else (1,'trained_documented_variant')
            if (metadata.get('schema_version'),metadata.get('kind')) != expected or metadata.get('paper_parity') is not False:
                raise ValueError('not a supported trained documented-variant checkpoint')
            model = cls(metadata['config'])
            boundaries = data['boundaries']
            if boundaries.shape != (len(metadata['rules']),2*model.boundary_count) or not len(boundaries):
                raise ValueError('invalid checkpoint rule matrix')
            model.rules = [VariantRule(row['rule_id'],boundaries[i],row['support'],row['source_image'],data[f'coordinates_{i}'])
                           for i,row in enumerate(metadata['rules'])]
            if not picture:
                model.set_parameters(data['parameters'])
            model.observations = [(data['previous'].copy(),metadata['observations'][0]),(data['current'].copy(),metadata['observations'][1])]
            if any(im.ndim != 2 or not im.size or not np.isfinite(im).all() or np.any((im < 0)|(im > 1)) for im,_ in model.observations) or model.observations[0][0].shape != model.observations[1][0].shape:
                raise ValueError('invalid checkpoint observation arrays')
            times = [parse_timestamp(x[1]['timestamp']) for x in model.observations]
            if (times[1]-times[0]).total_seconds() != model.config['data']['interval_seconds']:
                raise ValueError('invalid checkpoint temporal context')
            model.training_cutoff = parse_timestamp(metadata['training_cutoff'])
            if model.training_cutoff > times[-1]:
                raise ValueError('checkpoint training cutoff is in the future')
            for name in ('next_id','rulebase_version','lineage','training_history','training_frames','gaussian_state','observed_count'):
                setattr(model,name,metadata[name])
            model.last_labels = data['labels'].copy()
            if 'fcm_memberships' in data:
                model.last_fcm_memberships = data['fcm_memberships'].copy()
            model.rng.bit_generator.state = metadata['rng_state']
            if picture:
                from .picture_training import PictureState
                model.picture_state = PictureState(model.config,len(model.rules),model.observations[-1][0].size,data)
                tensors = model.picture_state.values
                model.gamma = float(tensors['alpha'])
                for rule in model.rules:
                    rule.h,rule.h_prime = tensors['h'],tensors['h_prime']
            else:
                model.optimizer = model._new_optimizer()
                model.optimizer.t = metadata['optimizer_t']
            for name in (() if picture else ('m','v','cumulative')):
                array = data[f'optimizer_{name}'].copy()
                if array.shape != model.parameters.shape or not np.isfinite(array).all() or (name == 'v' and np.any(array < 0)):
                    raise ValueError('invalid checkpoint optimizer state')
                setattr(model.optimizer,name,array)
            if model.uses_fwadam:
                if 'optimizer_extra_state' not in metadata:
                    raise ValueError('missing FWADAM+ checkpoint state')
                model.optimizer.restore_extra_state(metadata['optimizer_extra_state'])
            model.provenance = metadata.get('provenance',{})
            model.selection_summary = metadata.get('selection_summary',{})
            model.rule_history = metadata.get('rule_history',[])
            model.fit_timings = metadata.get('fit_timings',{})
            model.integration_usage = metadata.get('integration_usage',{})
            model.integration_details = metadata.get('integration_details',[])
            model.sample_windows = metadata.get('sample_windows',[])
            indices = metadata.get('training_target_indices')
            model.training_target_indices = None if indices is None else set(indices)
            model.trained = True
            return model
