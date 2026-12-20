# Predicting unseen arm and contact responses

The experiment asks whether a measurement from a previous task improves a forecast of what each candidate command will do. The primary comparison pairs the trained GRU with a GRU trained without prior experience. The MLP has the same calibration rule and temporal inputs. A timing estimator with a simple object-following rule tests the value of the learned model.

## Groups

1. Fit on lift, color picking, movement, two plate tasks and color placement. Use the tray task to select steps. Keep the held tasks out of fitting and checkpoint selection.
2. Score the five bowl and four stacking tasks from the nominal 13000 series as the primary analysis. Each task supplies two scenes. Report the panels with layout numbers 4012, 4013 and 4016 separately because training uses those numbers for different tasks. Keep button and insertion results separate.
3. Assess the two unused combinations of delay and friction as the primary conditions. Report the seven development settings and the intermediate condition separately. A condition takes effect after the common recorded history. A saved observation in each new setting supplies evidence before the query. The simulator and the scoring program know the setting.
4. Average equally across four fixed prior movements. Use the lift reach and raised movement at ticks 21 and 105, and the tray closing and carry movements at ticks 45 and 69. Each estimate sees one movement. Keep the other three as diagnostics. Neither calibration scene contributes training or target decisions.

## Outcomes

The primary endpoint is the mean Euclidean error in the difference between object displacements under two actions. Average over six unordered pairs, 12 control steps and tracked objects within a decision. Report absolute displacement, pinch and contact probability errors alongside it. Report active objects separately to expose the influence of stationary objects. Activity uses actual motion of at least 5 mm under any of the four commands and serves only for descriptive scoring.

The first control test measures recovery of the unmodified plan. A common frozen predictor trained with supplied physical settings predicts the ordinary response to the original command. Each candidate receives the mean of two trajectory distances from that fixed reference, one for the pinch point and one for the initially closest object. The first minimum wins. Only the evaluator may read the actual ordinary trajectory and candidate outcomes. Regret gives the extra distance over the best of the four. A perfect recovery can reproduce an unsuccessful plan. Report the count of decisions where an alternative changes task success and exclude decisions already successful at entry from that count.

## Interpretation

Average movements in each layout, then layouts within a task, then tasks equally. Average the three fits before uncertainty estimates. Bootstrap whole tasks with replacement and report individual task differences. The interval describes sensitivity to this small set of tasks, conditional on the two support scenes. The candidate forks share their trajectories and count as paired observations.

The matched model, arm-only and pad-only codes, empty code and a deliberately mismatched code isolate the contributions of the stored response. Compare against a separate retrained control without memory. A model supplied with true delay or friction serves as a diagnostic for what the imposed physical change allows. A separate comparison keeps the architecture, examples and update count fixed while pairing settings that differ in one factor. These tests measure short-horizon correction on specified simulator changes. Whole-task behavior, recognition of returning conditions, and autonomous acquisition require additional experiments.
