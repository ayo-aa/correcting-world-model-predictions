# Does a stored arm delay change which finger offset succeeds?

The primary question concerns the value of a prior timing observation when the best correction can depend on the current approach. The target is success before the end of the original recorded trajectory. The replay holds all later requests fixed and applies the offset throughout. Fresh replanning after a single intervention tests a distinct policy.

## Split and lock

Use the 120 fitting layouts and six tasks in the existing lag replay. Hold out one entire task at a time. Fit the model on the other five tasks, including all feature scaling and penalty selection. Repeat the selection on all six tasks for the final model. Earlier exploratory analysis examined the aggregate development results. Treat the 16 tray and 54 development layouts as secondary diagnostics. Write and hash separate predictions for all three groups before scoring either secondary group. Use no data from the new 108 layouts.

Each layout has five offsets, five delays and three pad settings. Give equal mass to each task, each layout within task, each delay and each observed pad setting within a delay. The primary model trains on all 15 physical settings. A separate restricted model uses all three surfaces at delay 0. It uses ordinary and low friction at delay 2 and ordinary and high friction at delay 4. Its omitted settings include delays 1 and 3, low friction at delay 4 and high friction at delay 2.

## Model and objective

Use the first qualifying closing window. Choose the object closest to the measured pinch point at the decision. Approximate the pinch path by the planned displacement of the wrist. The initial measurements are horizontal distance, vertical offset and finger closure. The proposal supplies the closest and final distances, vertical wrist displacement, mean closure and closure increase at closest approach. The controller sees one 12-step proposal. It receives no task, scene, friction, future state, observed outcome or deadline as a feature.

Let y(i,d,c,k) denote binary success at offset k for layout i, arm delay d and pad condition c. At each delay form four paired response targets by subtracting y(i,d,c,3) from each alternative and averaging over the included pad conditions. Fit four linear scores jointly by minimizing mean squared error on these targets plus a ridge penalty on the slopes. Offset 3 has score zero. Use the highest score and prefer 3 in a tie, then the smaller offset. These scores estimate differences in success probability.

Standardize the eight state features on each training fold, clipping transformed values to plus or minus three. Encode delay by z=(d-2)/2 and its square. Compare state alone, delay alone and their additive combination. The interaction model adds all products between the state features and the two delay features. Leave the intercept unpenalized. Minimize mean held-task paired squared error in the inner folds over penalties 0.01, 0.1, 1 and 10. Break ties toward stronger shrinkage. Include the training-selected constant, all five fixed offsets, the training-selected offset per delay where available and exact synchronization.

## Evaluation

First evaluate the true delay. Compare the interaction model with offset 3, the training-selected constant, the additive model, state alone and synchronization. The primary endpoint averages over all 15 settings. Also show the two previously withheld pairs, their two reverse crossings, all four crossings, ordinary friction, and ordinary friction at delays 1 and 3. The strongest fixed rule on the scored outcomes is a retrospective comparison.

Next use the stored distributions over delay estimates from the 24 practice layouts. Direct least squares on the first movement is the primary observation. Include the recurrent decoder and the calibrated readout as well as the informative command selector. Average over the recorded estimation noise or candidate distribution after choosing an action for each estimate. Score the following interventions on the same target and source.

* Matched practice shares the target delay.
* Erasure chooses the action maximizing the mean score over the five possible delays, before any observation. Also report the archived cleared decoder.
* Exchanged practice uses delay 4 minus the target delay and leaves delay 2 unchanged.
* A random derangement averages uniformly over the four different delays, preserving the source layout.
* Independent practice samples uniformly over all five delays, including the matched one.

Report paired successes, gains and losses. Estimate uncertainty by resampling entire layouts within each fixed task, separately for practice and target layouts. Carry all offsets, physical conditions and methods together. Use 20,000 paired resamples for the main comparisons. Report task means and leave-one-task-out sensitivity. These intervals condition on the fitted predictors and the available tasks. Overlapping training folds and one recorded continuation per layout limit inference about future training and replanning.

Evidence for the interaction requires an advantage over the additive model and the strongest fixed offset, with both paired intervals above zero. A transferred-information claim additionally requires gains over erasure, independent practice and direct synchronization. Treat all subgroup comparisons as exploratory. A failed comparison leaves an opportunity for a stronger method only if the available outcomes actually reward different choices.
