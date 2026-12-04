# Working notes: fly connectome, learning, and drone control

These notes are the reading record for the MUSE controller. They are meant to be edited as the model changes. Each paper section says what the authors actually did, the mechanism in enough detail to implement or argue with, and what it does or does not license in this repo.

The PDFs are in this folder. Five papers from the original list are not here because they are not licensed for a public repository. They are listed at the end, with what we still need from them.

The code this note is written against, after the biological flight pass:

- `muse/connectome.py` builds a signed sparse flight subgraph from the male CNS tables. Inhibitory transmitters are GABA and glutamate. `W_SYN = 0.275` mV per synapse is taken from Shiu et al. Seed patterns now include the central complex, the mushroom body, and the loom descending types, and part of the one-hop budget is reserved for their partners. The graph file currently in `data/flight` was built before that change, so those cells appear only when a rebuild is run.
- `muse/sensors.py` still receives a kinematic state, now with four context channels (goal heading, loom side, frontal loom, saccade age). HS and VS cells see optic flow, gated down at low airspeed. Halteres see angular rate only. Wing and campaniform cells see airspeed and the previous thrust command. Attitude angles are not a sensory input. Gains can be learned.
- `muse/policy.py` runs a few leaky steps and adds the sensory current onto the cell voltage instead of replacing it. A fixed fraction of the opposite HS and H2 activity is added back. The previous roll and yaw are subtracted from the ipsilateral HS drive. Synapses are frozen, scaled once per transmitter class, or unlocked. A small MLP critic reads the normalized observation, not the graph.
- `muse/circuits.py` supplies the compass, PFL3 comparison, mushroom-body depression, and loom arbitration when the loaded graph does not compute them.
- `muse/outputs.py` lets bilateral DNg02 cells set thrust and left-right steering descending cells set the turn. Wing-muscle pools are the fallback. A loom cue holds roll for the early part of a short pulse and yaw for the late part. Frontal loom reduces thrust.
- `muse/rl.py` trains with a squashed Normal, minibatch PPO, a KL limit, a running observation normalizer, and an optional penalty toward the biological counts. `scripts/train_curriculum.py` runs frozen hover, then type-scale menotaxis, then type-scale loom. Unlocked weights remain an ablation.

That split is already a form of co-inference: a biological graph proposes the computation, and a conventional learner adjusts gains, weights, and a value estimate. The papers below say which parts of that split are supported, and which parts are currently coarser than the biology.

## Two datasets, and why the names still transfer

Most of the brain papers are the female FlyWire / FAFB reconstruction (Dorkenwald, Schlegel, Matsliah, Shiu, Lappalainen’s optic-lobe compilation, the mushroom-body and central-complex connectomes from the hemibrain). The flight graph in this repo is built from the male CNS tables in `data/malecns`.

Do not copy body IDs from a FlyWire figure into the male graph. Do copy cell-type names and circuit motifs: HS/VS, T4/T5, EPG, FC2, PFL2/PFL3, DNg02, DNa03, Kenyon cells, MBONs, DANs. Schlegel’s result is exactly that types, not individual edges, are what repeats across brains. When an edge is weak or variable, treat the synapse count as a prior, not as a weight that must be reproduced.

## The control stack the papers actually describe

Flight is not one reflex. Schnell’s review is the map, and the other papers fill in the boxes.

1. **Stabilize.** Rotational optic flow is an error signal. The fly turns with the flow to cancel it. Horizontal-system (HS) cells carry yaw-like flow. Vertical-system (VS) cells carry pitch- and roll-like flow. Halteres add fast angular rate. Head and body do not share one controller: the head is more sensitive to acceleration, the body to velocity. During an intended turn this reflex is suppressed, or the turn cancels itself.

2. **Dodge or land.** Looming and small objects take a faster path: lobula columnar cells (LC, LPLC) onto a few descending neurons (DNp03, DNp06, and landing DNs). Free-flight turns are banked. They are roll, then a counter-roll and a yaw, finished in about 50 ms at peak rates above 1000°/s. A yaw-only policy is the tethered measurement, not the free-flight maneuver.

3. **Hold a goal.** The central complex keeps a heading bump (EPG) and a goal bump (FC2), both in world coordinates. PFL3 neurons compare them and emit a left or right steering command in body coordinates. That command reaches the lateral accessory lobe and descending neurons such as DNa03. Over longer flights the strategy is closer to “stay straight when the goal is ahead, bias the next saccade otherwise” than to a continuous proportional turn.

4. **Learn what is worth pursuing.** The mushroom body assigns valence. Kenyon cells hold a sparse sensory code. Dopamine neurons write an appetitive or aversive tag onto one compartment. Mushroom-body output neurons (MBONs) then bias approach or avoidance, and some of them reach descending neurons. This is the reward system. It is not the stabilizer.

5. **Turn the command into wing motion.** Descending neurons are few relative to the brain (about 1,300). They recruit each other. Wing power is a population code (DNg02 and the power muscles), not a single spike meaning “thrust = 0.3”.

A drone stack that follows the biology therefore has an inner stabilizer, a saccade or avoidance path that can inhibit that stabilizer, a slow goal comparator, and a learned valence signal that chooses the goal. The connectome is the wiring of those pieces. The conventional network is the part that maps sensors the fly does not have (or that we have not modeled) onto that wiring, and that maps the motor pools onto the vehicle we actually fly.

## A. The wiring resources

### Dorkenwald et al. 2024 — the adult female brain

`01_dorkenwald_2024_nature_adult_brain_wiring.pdf`
Nature. https://doi.org/10.1038/s41586-024-07558-y

This is the FlyWire connectome: 139,255 proofread neurons and 54.5 million chemical synapses in one adult female brain, with neurotransmitter predictions and cell-type annotations. The companion annotation paper is Schlegel et al.; the optic lobe is Matsliah et al. The browser is Codex (https://codex.flywire.ai).

What matters for a controller is not the raw edge list. They build a projectome, a neuropil-to-neuropil matrix, and they trace information from sensory and ascending neurons to motor, endocrine, and descending neurons. There are 1,303 descending and 2,362 ascending neurons in their accounting. The reconstruction includes both optic lobes, the suboesophageal zone, and the neurons that leave through the neck connective. The hemibrain, which the mushroom-body and central-complex papers use, does not.

Their worked example is the ocelli, not the compound eye. Ocellar interneurons (OCG01) tile each ocellus. Downstream cells in the posterior slope get inhibitory input from the ipsilateral ocellus and excitatory input from the contralateral one, so the pathway computes a difference between the eyes. DNp28, one descending neuron per side, carries that signal into the wing, haltere, and neck tectula of the nerve cord. The same style of trace, from photoreceptors of the compound eye out to descending neurons, is how they argue that a wiring diagram can propose a sensorimotor mechanism before anyone records it.

Use this paper as the existence proof that a sensory-to-descending path can be read out of the graph. Do not treat every synapse count as a biophysical weight. Shiu shows what happens when you do that with one global scale. Lappalainen shows what happens when you let the scale differ by cell type and then check the neurons one by one.

### Schlegel et al. 2024 — which edges are allowed to matter

`02_schlegel_2024_nature_whole_brain_annotation.pdf`
Nature. https://doi.org/10.1038/s41586-024-07686-5

They annotate 8,453 cell types on the FlyWire brain (3,643 already proposed in the hemibrain, 4,581 new, mostly outside the hemibrain volume). The hierarchy they want people to use is flow, then superclass, then class, then cell type. Flow is the coarse split into intrinsic, afferent, and efferent.

The important methodological claim: a cell type is a group of cells that are each more similar to their counterparts in another brain than to any other cell in their own brain. Under that definition, nearly every hemibrain neuron has a morphological match in FlyWire, but about one third of the hemibrain type names do not reidentify cleanly. Counts and strong connections are stereotyped. Weak connections are not. In the mushroom body they see a homeostatic pattern: the absolute amount of excitatory input is adjusted across brains while the excitation-to-inhibition ratio stays put.

For training, that says: freeze the strong, repeated edges; treat weak edges and exact synapse counts as uncertain; if a learned weight blows up the E/I balance of a compartment, it has left the biological regime Schlegel measured.

### Matsliah, Yu et al. 2024 — the optic lobe as a parts list

`03_matsliah_2024_nature_visual_system_wiring.pdf`
Nature. https://doi.org/10.1038/s41586-024-07981-1

About 38,500 neurons are intrinsic to the right optic lobe, plus photoreceptors and the boundary cells that leave it. The neuropils are lamina, medulla, lobula, and lobula plate. Most neurons are columnar and repeat once per visual column. The cell types are fewer than the cells, which is why a convolutional model is a fair approximation.

Boundary cells are the interface to the rest of the brain:

- Visual projection neurons leave the optic lobe for the central brain. HS and VS tangential cells, and the lobula columnar looming detectors, are in this set.
- Visual centrifugal neurons bring central-brain signals back into the optic lobe. That is the anatomical route for an efference copy or a state gain.
- A smaller set links the two optic lobes.

T4 (ON, bright edges) and T5 (OFF, dark edges) are the first direction-selective cells. Each comes in four subtypes, one per cardinal direction, and they tile the four layers of the lobula plate. HS and VS cells pool those layers. `sensors.py` now drives those cells with optic flow rather than with Euler angles. It still skips the columnar ON/OFF layer. A later version can put a small optic-flow or FlyVis-style network in front of those cells and keep the same downstream graph.

## B. Flight vision and course control

### Schnell 2025/2026 — the review to keep open

`05_schnell_2026_trends_visually_guided_flight.pdf`
Trends in Neurosciences. https://doi.org/10.1016/j.tins.2025.12.005

This is the single best map from stimulus to muscle for the thesis. The argument is that a small brain flies by stacking behaviors and by changing the same neurons with state, rather than by building a separate circuit for every maneuver.

**What the behaviors are.** Straight segments alternate with saccades. The optomotor response turns the fly with large-field rotation so that retinal slip falls. Optic flow also controls height and forward speed. A vertical stripe can be fixated, or used as a compass landmark for menotaxis. Small objects are often aversive. Lateral loom triggers an escape saccade. Frontal loom triggers landing, which is leg extension, not a turn. Polarization, an artificial sun, or a panorama can hold a heading for dispersal.

**How they measure it, and why our sim can lie.** Tethered flies report a turn as left-minus-right wing-stroke amplitude, or as yaw torque. That measurement lasts longer than a free-flight turn and cannot tell roll from yaw. Free-flight saccades in *Drosophila hydei* are banked: roll to change direction, then counter-roll and yaw to point the body along the new path. Peak rates exceed 1000°/s and the turn is over in about 50 ms. Spontaneous saccades use a stereotyped axis and vary the torque. Looming saccades vary the axis so the fly turns away from the threat; a frontal threat makes the fly pitch up and briefly fly backward. If the sim only rewards yaw rate, it is training the tethered measurement.

**The stabilizer.** Photoreceptors R1–R6 feed motion vision. L1 and L2 split ON and OFF. T4 and T5 are the elementary motion detectors and are required for both the optomotor response and looming. About 60 lobula-plate tangential cells pool them. Silencing HS cells mainly hurts the head response, not the wings, so wing optomotor control has a parallel path. Silencing T4 and T5 in free flight does hurt the ability to fly straight and to compensate for a damaged flight system. HS cells synapse, chemically and electrically, onto descending neurons. DNp15 (DNHS1) gets strong input from HSN and HSE. An inhibitory network in front of it prefers rotation over translation, which matters as soon as the animal is moving forward. DNp15 targets neck and haltere neuropil. DNg02, covered by Namiki, changes wingbeat amplitude on both sides and is also implicated in the optomotor response, but its direct link to the tangential cells is still open.

**State and efference copy.** During flight, octopamine raises the resting potential of HS and VS cells and extends the speed range they respond to. That matches the faster image motion of forward flight. Octopaminergic neurons also regulate forward speed after a perturbation. Separately, HS cells receive a motor-related input that is not visual. It arrives during voluntary turns and suppresses the visual response, strongest in HSN. Without that suppression, the optomotor reflex would fight the turn the fly just chose. Looming can suppress HS even when the fly has not yet turned. The policy now subtracts the issued roll and yaw from the ipsilateral HS drive on the next step. It does not yet raise HS and VS gain with the flight state, which is the octopamine half of the same paragraph.

**Gaze is three actuators.** Head optomotor responses lead the body. The head handles higher frequencies and behaves like a derivative controller. The body handles lower frequencies and behaves like a proportional controller. The retinas themselves can move, shifting the image by up to about 15°, with quick resetting flicks during a long stimulus. Haltere input sums with visual input for the wings. For the head, vision dominates, but losing the halteres shrinks the head response at high speed. Neck motor neurons encode a target head angle, not a velocity, and they only spike to vision when haltere and antennal signals are also present, at least in blowflies.

**Escape and landing.** LC4, LPLC1, and LPLC2 detect loom and synapse onto descending neurons in the optic glomeruli, which is why the reaction is fast. DNp03 prefers loom on the ipsilateral side. A long spike burst after the stimulus predicts that a saccade will actually be released, and activating DNp03 changes direction in free flight. DNp06 responds to loom from either side, so it is a poor candidate for the direction of the turn. DNa15 and DNb01 are active in both spontaneous and loom-evoked saccades. VES041 can suppress saccades and thereby favor straight flight. DNp07 and DNp11 drive landing to frontal loom, and they barely spike unless the fly is already flying. Octopamine can substitute for that flight state in DNp07. Two histaminergic ascending neurons turn on just before flight starts and are downstream of DNg02. Direct ascending input onto descending neurons is otherwise rare.

**Navigation during flight.** EPG compass neurons track head direction as a bump in the ellipsoid body. In tethered flight that bump needs vision; walking flies can hold it in the dark with leg proprioception. Silencing EPG neurons during flight makes the fly fixate a stripe in front instead of holding an arbitrary angle to it. The mapping from scene to bump is plastic and depends on inhibitory visual ring neurons and dopamine. hΔB neurons in the fan-shaped body encode travel direction in world coordinates, which is not the same as head direction once the body is banked. PFNd and PFNv carry heading as a sinusoid whose amplitude is modulated by translational optic flow, thought to arrive through the noduli. FC2 encodes the goal angle. PFL2 and PFL3 compare goal and heading. PFL3 axons in the left and right lateral accessory lobe become the turn command. DNa03, which sits in that network, drives turns in both walking and head-fixed flight and connects to the saccade neuron DNa15. A goal can be changed by punishment, and the proposed flight strategy is to lengthen straight segments when the goal is ahead and to bias saccades toward it otherwise. Path integration back to a food source is shown for walking, over short distances. It is not established for flight.

**What she lists as open, which is our problem statement.** How odor or airflow changes visual salience. How haltere and wing proprioception edit steering commands. Whether one descending neuron can produce a whole free-flight saccade or only one axis of it. How the nerve cord turns a descending command into muscle coordinates. How central neurons, which are only a fraction of the input onto a descending neuron, change that command.

### Pokusaeva, Satapathy et al. 2024 — left and right flow are not independent

`06_pokusaeva_2024_natcomms_optic_flow_course_control.pdf`
Nature Communications. https://doi.org/10.1038/s41467-024-53173-w

The optomotor reflex is too simple a behavior to explain the lobula-plate network. Local flow is ambiguous: the same patch of motion can come from a rotation or from a translation past a nearby object. They ask how the fly resolves that by combining the two eyes.

Each hemisphere has three HS cells, which respond with a graded potential to front-to-back motion, and the spiking cells H1 and H2, which fire to back-to-front motion. Direction tuning comes first from which T4/T5 columns they sample. It is sharpened by synapses among the tangential cells. Most of those synapses are electrical, through ShakB gap junctions. Gap junctions between cells on the same side let a cell see motion outside its own dendrites. This paper shows that the electrical coupling *between* the two sides is required for ordinary course control, and that it operates together with chemical synapses in the HS–H2 network to set both the direction and the time course of the turn.

The behavioral result to steal: one-sided front-to-back flow and one-sided back-to-front flow do not produce mirror-image versions of the same reflex. Wild-type flies treat monocular and unilateral flow differently, and the sign of the response depends on which eye and which direction. A controller that subtracts left HS from right HS will miss that. The gap junctions are also evidence that a linear signed synapse, which is all our graph has, cannot express every operation even in this early circuit. If bilateral course control fails in the sim, the missing piece is as likely to be an electrical, nonlinear coupling as a bad PPO run.

## C. Deciding where to go

### Hulse, Haberkern, Franconville et al. 2021 — the central complex as a wiring diagram

`08_hulse_2021_elife_central_complex_connectome.pdf`
eLife. https://doi.org/10.7554/eLife.66039

The central complex is a midline structure of about 3,000 neurons: ellipsoid body, fan-shaped body, protocerebral bridge, and the paired noduli. It is the region for holding a behavioral policy over minutes, not for the 50 ms saccade. In the fly it is required for heading in flight and walking, for time-of-day changes in locomotion, for visual spatial memory, and for tracking sleep need.

Before this paper, compass models assumed a ring attractor and a set of vector operations without a measured wiring diagram. The paper is that diagram, from the hemibrain electron-microscopy volume. They find the motifs that would maintain a head-direction bump by local excitation and broader inhibition, shift it with turns, and combine it with other sensorimotor vectors. They also find pathways that can turn those computations on or off with context and internal state, which is the anatomical version of “only navigate when it matters.”

Use it as the parts list for a goal module: compass neurons, shift neurons, fan-shaped-body column types, and the outputs toward the lateral accessory lobe. The functional proof that heading and goal are compared on PFL3 is the next paper, not this one. This paper is why that comparison is even possible to write down cell by cell.

### Mussells Pires et al. 2024 — heading minus goal equals turn

`09_mussells_pires_2024_nature_egocentric_steering.pdf`
Nature. https://doi.org/10.1038/s41586-023-07006-3

This is the cleanest decision circuit in the set, and it is the one to implement before any learned policy for “where should I go.”

EPG neurons carry the fly’s current heading as a bump. The heading is allocentric: it is an angle in the world, not “left of my nose.” FC2 neurons carry a second bump, the goal angle, in the same coordinate system. Activating a slice of FC2 makes a walking fly adopt the corresponding heading and then walk forward. EPG and FC2 both synapse directly onto PFL3. During goal-directed walking, a PFL3 cell’s spike rate depends on both angles at once. The axons of PFL3 leave toward the left or the right lateral accessory lobe, and the model built from the anatomy says those axons are the left and right steering commands.

The model is a comparison, not a classifier. Two population sinusoids, or two bumps on a ring, are subtracted by the structured EPG and FC2 input onto PFL3. The output is an egocentric signal large enough to turn the animal toward the goal and near zero when the two angles match. Silencing subsets of PFL3 in a navigational memory task reduces the fly’s ability to hold an arbitrary goal, and the size of the deficit matches the model’s prediction. That is the rare case where knocking out a predicted fraction of a circuit gives a predicted fraction of a behavior.

The experiments are in walking flies. Schnell’s review is why it still belongs in a flight controller: the same PFL neurons and DNa03 are the candidates for biasing flight saccades, and flight is exactly the condition in which head direction and travel direction come apart. A banked turn means the compass and the velocity vector are different signals. hΔB, not EPG, is the travel direction. A drone that yaws in place can ignore that distinction. A drone that banks cannot.

## D. The reward system

### Aso et al. 2014 — the mushroom body as a learning machine

`10_aso_2014_elife_mushroom_body_architecture.pdf`
eLife. https://doi.org/10.7554/eLife.04577

This is the architecture paper, from light microscopy and genetic labels, before the synapse-level connectome. It is still the right functional picture.

Roughly 2,000 Kenyon cells carry the sensory representation as parallel axons through the lobes. Twenty-one types of mushroom-body output neuron tile those axons with their dendrites, forming 15 compartments. Twenty types of dopaminergic neuron send axons into one compartment, or at most two. The compartments are the memory units. A dopamine neuron and an output neuron that occupy the same compartment form a teaching site: when the sensory cells and the dopamine cell are active together, the synapse from Kenyon cell to output neuron changes, and the valence of that sensory pattern shifts.

Output axons leave the lobes for five other neuropils. Three output types also form a feedforward chain inside the lobes, so the compartments are not perfectly independent. The logic the authors draw is associative and local. Odor identity is distributed across Kenyon cells. Valence is written per compartment. Approach or avoidance is the balance across output neurons, not a single reward scalar.

For the drone, the useful translation is: do not backpropagate a crash penalty into every synapse of the flight graph. Write it into a small set of modulatory channels that reweight a sensory-to-action map. The stabilizer should keep working while the goal changes.

### Li, Lindsey et al. 2020 — the same circuit, now with synapses

`11_li_2020_elife_mushroom_body_connectome.pdf`
eLife. https://doi.org/10.7554/eLife.62576

The hemibrain connectome of the adult mushroom body. It confirms the 15 compartments and adds the paths Aso could not see.

Sensory input is not only olfactory. Olfactory projection neurons enter the main calyx. Visual projection neurons reach the accessory calyx, and there are thermosensory inputs as well. So a visual pattern can, anatomically, be the thing that gets a valence. The transfer from Kenyon cells to output neurons is structured by modality, and the dopamine neurons modulate that transfer compartment by compartment. Output neurons converge on one another outside the lobes. Some output neurons synapse directly onto descending neurons, which is the path from “this cue is bad” to a turn or a stop. There is also connectivity between the mushroom body and the central complex, so valence and heading are not sealed off from each other. Dopamine neurons receive feedback from the output neurons, which is the recurrence you need for extinction, reversal, and for a stored memory to change the next lesson.

The learning rule used by the field, and assumed by this wiring, is coincidence of Kenyon-cell activity and dopamine, depressing the Kenyon-cell to output synapse, which shifts the balance of approach and avoidance output neurons. Li does not re-demonstrate that physiology. Li shows the wires that make it compartment-specific, multimodal, and able to reach motor neurons.

If we add a reward head to MUSE, this is the target: a small Kenyon-cell layer on top of visual or state features, a handful of signed teaching channels, and a readout that biases the PFL goal or the saccade gate. It should not replace HS, VS, or the motor pools.

### Ardin et al. 2016 — that circuit, implemented, steering a route

`19_ardin_2016_plos_mushroom_body_route_memory.pdf`
PLOS Computational Biology. https://doi.org/10.1371/journal.pcbi.1004683

They take a spiking mushroom-body model built for fruit-fly odor learning and show that it can store a visual route for a desert ant. The network is deliberately crude at the front end, because nobody knows the real visual preprocessing into the ant mushroom body.

The sizes they used: 360 visual projection neurons, one per pixel of a downsampled view; 20,000 Kenyon cells, each listening to 10 random projection neurons and requiring several of them to fire, so the code is sparse (on the order of 200 cells active per view); one extrinsic output neuron. Learning is a three-factor rule. Pre- and postsynaptic timing tags a synapse, and a global reinforcement pulse then depresses the tagged Kenyon-cell output. One pairing is enough to knock the relevant weights nearly to zero. After that, a familiar view drives the output neuron less. The agent scans headings and picks the direction with the lowest output, which is the most familiar view.

The reinforcement they assume is internal: the home vector from path integration getting shorter. In the experiment they store about 80 views along an 8 m real ant route, one every 10 cm, each presented for 40 ms plus a brief reward pulse. The same circuit distinguishes on-route views from the very similar views obtained by looking the wrong way. The storage estimate, once the sparse code is taken seriously, is hundreds of independent images.

This is a complete, small, reward-guided controller. It does not need a value network. It needs a sparse expansion, a depression rule, and a scan or a set of heading-conditioned copies. On a drone the scan can be replaced by evaluating a few candidate yaw or roll offsets. The failure mode is also clear: it follows familiarity, so a loop of similar texture can trap it, and it does not by itself produce a metric goal in the style of PFL3.

### Wei, Guo and Webb 2024 — sparse reward, still on the mushroom-body motif

`20_wei_2024_plos_sparse_reward_mushroom_body.pdf`
PLOS Computational Biology. https://doi.org/10.1371/journal.pcbi.1012086

Standard reinforcement learning struggles when the reward arrives only at the goal. They propose that axo-axonal gap junctions among Kenyon cells could act as a resistor network. An active cell is the current state. Conductances are state transitions and the actions that cause them. Current flowing toward a target state is a directional signal the animal can follow before any external reward. Experience changes the conductances, so the graph becomes a map of the task. They show the algorithm learns under sparse reward, and they are explicit that this is a hypothesis about the mushroom body, not a measurement. Chemical axo-axonic synapses could play a similar role if the gap junctions turn out not to be plastic.

Use this when the only drone reward is “reached the pad” or “crashed.” Ardin’s rule needs a teaching signal along the route. Wei’s rule can bridge a route from a single terminal reward, at the cost of storing transitions rather than views. Neither paper flies a vehicle.

### Lochner, Honerkamp, Valada and Straw 2024 — do not confuse the fly’s reward with a return

`21_lochner_2024_frontiers_rl_insect_navigation.pdf`
Frontiers in Computational Neuroscience. https://doi.org/10.3389/fncom.2024.1460006

This is a theory paper that sets the insect navigation base model next to reinforcement learning. The base model, following Webb, has three pieces: a path-integration home vector in the central complex, vector memories of salient places, and view memories that do not need to be stored in order. The mushroom body is the candidate for the view memories. The question is whether those circuits implement something like SARSA or Q-learning.

The mapping they consider: Kenyon cells as a state (or state-action) code, mushroom-body output neurons as action values, dopamine neurons as the reinforcement, and a three-factor plasticity rule at the Kenyon-cell to output synapse so that only the taken action is updated. Action selection might be inside the mushroom body, by competition among output neurons, or downstream in the central complex. They also walk through Wystrach’s two-sided model, in which the central complex computes whether the nest is to the left or the right and that signal trains two mushroom-body copies. That internal signal is not an external reward. If an agent treated it as a return to maximize, it would be paid more for pointing further away from the nest, which is the opposite of homing.

That warning applies directly to MUSE. A reward built from “heading error is large” will train the policy to keep the error large if the objective is the sum of rewards. The fly papers use signed steering (PFL3) or a familiarity minimum (Ardin), not an unsigned error as a reward. If we use PPO, the reward should be progress, survival, or a sparse goal, and the heading error should enter as a feature or as the PFL3 computation, not as the thing being summed.

## E. From a decision to the wings

### Namiki et al. 2022 — thrust is a population, not a command neuron

`13_namiki_2022_biorxiv_flight_descending_neurons.pdf`
bioRxiv preprint of the Current Biology paper. https://doi.org/10.1101/2021.08.05.455281
Published version: https://doi.org/10.1016/j.cub.2022.01.008

Flies hold a heading for hours, and they can fly straight with half a wing missing, which requires a sustained, large, bilateral change in wing kinematics. Torque scales steeply with wing length, so the motor system must make fine adjustments over a wide range.

DNg02 is unusual among descending neurons. Most types are a single bilateral pair. DNg02 is a population of at least 15 pairs with nearly the same shape. They arborize in the gnathal ganglia and descend to a compact cloud in the dorsal nerve cord, where the flight motor neurons are. Activating more of them, in different split-GAL4 lines that hit different numbers of cells, changes wingbeat amplitude across a wide range. Imaging during flight shows that they respond to visual motion in the direction that would be useful for continuous bilateral control. The preprint’s claim is a population code: both how many cells are active and how strongly each fires set the kinematic output.

`outputs.py` already pools power muscles (DLM, DVM) into one thrust signal. Namiki says the descending drive onto that pool should also be a pool. A single DNg02 unit in the graph, or a single learned scalar on the whole power pool, will not have the dynamic range they measured. Bilateral amplitude (thrust) and left-right difference (steering) are separate codes. Mixing them in one motor readout will make every correction cost forward speed.

### Braun, Hurtak, Wang-Chen and Ramdya 2024 — descending neurons recruit each other

`14_braun_2024_nature_descending_networks.pdf`
Nature. https://doi.org/10.1038/s41586-024-07523-9

There are about 1,300 descending neurons from the brain to the nerve cord. A few of them look like command neurons: activating one pair is enough to start a recognizable behavior. This paper shows that those cells do not act alone. They synapse onto other descending neurons and co-activate them. The behavior falls apart if that recruited network is blocked; the command cell alone produces a fragment. The networks form behavior-specific clusters, and the clusters inhibit one another.

So a “turn” descending neuron is a handle on a module, not the motor program. Schnell’s observation that DNp03 connects to DNa15 and DNb01 is one instance. For the model, two consequences:

- Stimulating or reading out one descending type should be allowed to spread through the descending subgraph. Zeroing those edges will make behaviors that the connectome only expresses as a group.
- Mutual inhibition between clusters is a built-in arbitration between stabilizer, escape, and landing. If our PPO action vector can demand thrust, roll, and a landing-like output at the same time, we have removed an inhibition the nervous system appears to have.

## F. Putting a connectome inside a neural net

Three different bargains are on offer. They should not be mixed without saying which one is in force.

| Bargain | What is frozen | What is learned | Who |
| --- | --- | --- | --- |
| Count is the weight | Edges and synapse counts, one global scale | Almost nothing, or only the stimulus | Shiu |
| Count is a prior | Which types connect, and the relative counts | One scale and one sign-consistent strength per type pair, plus time constants | Lappalainen |
| Topology is a prior | Which cells connect | Every synapse weight, plus input and output gains | Current MUSE policy, and the BPU only at the input and output |

### Shiu et al. 2024 — the whole brain as one leaky integrator

`16_shiu_2024_nature_computational_brain_model.pdf`
Nature. https://doi.org/10.1038/s41586-024-07763-9

They simulate all 127,400 proofread FlyWire neurons (materialization v630) in Brian2. No task training. The only free parameter is the millivolts per synapse.

The cell is leaky integrate-and-fire with an alpha synapse:

- resting and reset potential −52 mV
- threshold −45 mV
- refractory period 2.2 ms
- membrane resistance 10 kΩ·cm², capacitance 2 µF/cm²
- synaptic decay 5 ms
- spike delay 1.8 ms
- `Wsyn = 0.275` mV, chosen so that sugar neurons firing at 100 Hz drive the proboscis motor neuron to about 80% of its maximum

A spike from j adds `wj,i` to a conductance-like variable `gi` on i. `wj,i` is the synapse count times `Wsyn` times +1 or −1. GABA and glutamate are inhibitory. Acetylcholine and the monoamines are excitatory. Each neuron is entirely one or the other, using the majority neurotransmitter prediction above a cleft-score cutoff. Baseline rate is zero. Input is Poisson stimulation. One second of the sugar circuit takes on the order of five minutes per CPU thread, and they run 30 trials.

With that, activating sugar or water sensory neurons predicts the interneurons and motor neurons required for feeding, and those predictions hold up under optogenetics. Taste modalities interact in the model the way they do in the fly. The same untrained network, given mechanosensory neurons, lights up the antennal grooming circuit.

This is the strongest evidence that synapse counts plus a sign are already a computation, for some circuits. It is also a warning about scale. A whole-brain spiking sim is expensive, and the circuits they validated are feeding and grooming, not flight. Flight has non-spiking graded cells in the optic lobe, electrical synapses, and octopamine changing gains with behavioral state. None of those are in the model. Our `W_SYN` copy is appropriate as an initialization. Using it as a frozen weight for HS cells, which do not spike, is an extrapolation Shiu did not test.

### Lappalainen et al. 2024 — freeze the wire, train the scales, check every cell type

`15_lappalainen_2024_nature_connectome_constrained_networks.pdf`
Nature. https://doi.org/10.1038/s41586-024-07939-3
Code: https://github.com/TuragaLab/flyvis

They assemble earlier optic-lobe reconstructions into one local motion circuit and tile it across a hexagonal lattice. The model covers the central visual field of the right eye: 64 cell types, 721 columns, 45,669 neurons, 1,513,231 connections. Columns are treated as periodic, so a synapse count depends only on the two cell types and their relative column offset.

Neurons are single-compartment, passive, leaky, and linear. Most early visual cells do not spike, so a spike model would be the wrong simplification. Neurotransmitter release is a threshold-linear function of voltage. CT1, which spans the whole optic lobe, gets one compartment per column. Time constant and resting potential are shared by all cells of a type. The sign of a connection is shared by a type pair. The strength of one synapse is shared by a type pair, and the actual weight is that strength times the synapse count. The free set is 734 numbers, against more than a million weights if the connectome were ignored.

They train those 734 numbers, in PyTorch, so that a small decoder reading the network’s voltages predicts optic flow on natural video. The decoder is not allowed to compute motion by itself. It sees only the current activity of medulla and deeper cells, so the time comparison has to happen inside the recurrent fly circuit. After training, the network splits into ON and OFF channels and produces direction selectivity in T4 and T5. The voltage predictions match experiments from 26 studies, cell type by cell type. The authors’ broader claim is that this works because biological networks are sparse: connectivity plus a known task is enough to pin down the rest.

This is the template for a visual front end in front of our HS and VS cells. It is also the argument against training every synapse in the optic lobe. Once every count can change independently, the model can solve optic flow with a solution no fly uses, and the cell-type checks stop meaning anything. The honest place for a free weight is downstream, where the task (a drone) is not the task the circuit evolved for, or on the type-level scales, as they do.

### Yu et al. 2025 — freeze the weights entirely, train only the ports

`17_yu_2025_arxiv_biological_processing_units.pdf`
arXiv:2507.10951. Preprint, not peer-reviewed.

They take the whole larval connectome, about 3,000 neurons and 65,000 signed weights, and run it as a fixed recurrent reservoir. Only the matrix from the task input onto the neurons, and the matrix from the neurons onto the task output, are trained. The larval weights never move.

On that setup the unmodified circuit reaches 98% on MNIST and 58% on CIFAR-10, above MLPs of the same size. Expanding the connectome with a degree-corrected stochastic block model that keeps the block structure improves CIFAR-10. Ablating sensory subsystems does not hurt all tasks equally. For chess, a graph-network plus this reservoir, trained on 10,000 games, reaches 60% move accuracy, and a CNN plus the reservoir at about 2 million parameters beats a transformer of similar size. With a depth-6 minimax search at test time they report 91.7%.

Two limits, both stated here so we do not over-claim. It is a preprint. And the larva does not fly; the reservoir is being asked to be a general computer, not a flight controller. The engineering idea is still the one to try on the male flight subgraph: freeze the signed counts, train a sensory encoder and a motor decoder, and only then unlock type-level scales if the frozen graph cannot hover. That is a cleaner co-inference experiment than starting with every synapse free, which is what the current policy does.

### Wang-Chen et al. — a body, with a slot for each of the above

`18_wangchen_2023_biorxiv_neuromechfly_v2.pdf`
bioRxiv of NeuroMechFly 2.0. The version of record is Nature Methods 2024, https://doi.org/10.1038/s41592-024-02497-y

The preprint in the folder already has the pieces we would reuse. The fly is a MuJoCo body with vision, smell, adhesion, and terrain. Behaviors are closed loops, not replayed kinematics.

Their multimodal demo is explicitly modular, and it is the closest existing “bio compute plus ML compute” system:

1. A vision module, a convolutional net on the hexagonal eye, trained supervised to report object direction, distance, retinal location, and size.
2. A decision module that takes those features plus left and right odor and outputs a turning bias. This module is trained with reinforcement learning.
3. A two-dimensional descending command derived from that bias.
4. A low-level pattern generator and sensory feedback that actually move the legs.

They also note that the raw retinal intensities are available, so the vision module can be swapped for an optic-flow algorithm or a connectome-constrained network without retraining the legs. The published Nature Methods paper adds odor-plume navigation and fly-following with a connectome-constrained visual network. The preprint’s main learned demo is still a CNN, not FlyVis. Either way the lesson is the interface: retina in, a small descending code out, a separate motor plant. They did not fly the animal. Wing and haltere geometry exist in the body, and flight control is future work.

## G. Getting a network onto a small drone

### de Croon et al. 2022 — attitude from optic flow, without an accelerometer

`23_decroon_2022_nature_optic_flow_attitude.pdf`
Nature. https://doi.org/10.1038/s41586-022-05182-2

Insects do not have a dedicated gravity sensor. Quadrotors usually estimate attitude by low-pass filtering the accelerometer, which works because, on average, thrust and gravity set the acceleration direction. This paper asks whether optic flow plus a motion model is enough.

The model is any unstable flyer whose attitude points the thrust: a quadrotor, a fly, or a tailless flapping wing. Optic flow gives angular and linear velocity information, mixed with the unknown distance to the scene. Combined with the model, pitch and roll become observable most of the time. Hover is the exception: if the vehicle is not translating, optic flow no longer reveals attitude. They prove the closed-loop system is still stable. The controller passes through the unobservable condition instead of requiring it to be avoided. Real flights are stable and slightly oscillatory, which is what the proof predicts. On a flapping-wing robot the leftover high-frequency shake from the wings improves observability. They predict that a fly’s head and body attitude should vary less at higher forward speed, because translation makes attitude easier to see.

This is the inner loop if we ever want to drop the accelerometer, and it is the right inner loop to put under a connectome that expects optic flow rather than Euler angles. `sensors.py` currently feeds roll, pitch, and angular velocity as if they were known. de Croon is how a vision-only front end could supply them, with a known failure mode at hover. The slight oscillation is a feature of the controller, not a tuning error. A reward that punishes all oscillation will fight the mechanism that keeps the attitude observable.

### Hagenaars, Paredes-Vallés, Bohté and de Croon 2020 — a spiking net in a real landing loop

`25_hagenaars_2020_arxiv_neuromorphic_mav_landing.pdf`
IEEE Robotics and Automation Letters, from arXiv:2003.03118

They evolve spiking networks that land a micro air vehicle using the divergence of downward optic flow. Divergence is the signal insects and earlier robotic controllers use for time-to-contact: it rises as the ground approaches, and it does not require a metric altitude. The policies are evolved in a stripped-down simulation and transferred to a real vehicle. Spike rate stays low. The resource result is the one to remember: a single spiking neuron is enough for high-resolution divergence control. They present this as the first spiking network inside the control loop of a real flying robot.

Landing is the behavior where Schnell separates frontal loom (legs out, descend) from lateral loom (turn away). A one-neuron divergence loop is a credible ventral policy sitting next to the connectome, not inside it. It also shows that “neuromorphic” does not have to mean “the whole brain.” The flight graph can output a desired divergence or a desired thrust, and a tiny learned or evolved loop can close it.

### Kaufmann et al. 2023 — the perception / policy split that has actually won

`26_kaufmann_2023_nature_champion_drone_racing.pdf`
Nature. https://doi.org/10.1038/s41586-023-06419-4

Swift races a physical quadrotor, using only onboard camera and inertial sensors, at the level of human world champions. The system is two networks. A perception module compresses images and inertial readings into a low-dimensional state. A feedforward policy, trained with model-free on-policy reinforcement learning in simulation, turns that state into commands. The sim-to-real step that they say was essential is a nonparametric noise model fit on the real aircraft, covering both sensing noise and the leftover dynamics error. The policy never sees raw pixels.

The track used for the comparison had seven gates in a 30 × 30 × 8 m volume and a 75 m lap. Swift and the human pilots flew the same class of airframe. After a week of practice for the pilots, Swift won races against each of three champions, including two league world champions, and recorded the fastest lap.

For MUSE the transferable design is the cut, not the speed. The connectome should sit where Swift’s policy sits: it consumes a low-dimensional state and emits commands. A separate perception net, or a classical state estimator, deals with pixels and IMU bias. Training in simulation only works if the noise and the unmodeled moments are measured on the vehicle and put back into the sim. A connectome policy that is perfect in a noise-free plant will not be a test of the connectome.

### Ferede, de Croon, De Wagter and Izzo 2024 — commands all the way to the motors

`27_ferede_2024_arxiv_end_to_end_quadcopter.pdf`
Robotics and Autonomous Systems. arXiv:2304.13460

Most learned flight controllers output thrust and body rates to a trusted inner loop. That inner loop spends control authority on its own robustness, so the learned policy cannot be optimal. G&CNets instead map state directly to motor speed. They are trained on a dataset of energy-optimal trajectories of a 3D quadrotor model that includes drag, aerodynamic effects, and actuator delay.

The reality gap they measured in hover-to-hover flights was dominated by unmodeled roll, pitch, and yaw moments, not by a generic “sim is wrong.” The fix is to estimate those three moments on board and give them to the network as extra inputs. The network is trained on optimal trajectories of a model that already has constant external moments, so it knows how to replan when the estimate is nonzero. With that feedback, energy-optimal hover-to-hover transfers, and on a waypoint task the adaptive network beats a differential-flatness controller on energy and robustness.

If MUSE grows from “output thrust, roll, pitch, yaw” to “output four motor commands,” this is the paper. The connectome readout stays in the thrust-and-moment coordinates it already has. A thin residual network, or a Ferede-style moment input, absorbs the vehicle. Letting PPO learn motor mixing inside the flight graph will use biological synapses to fit a propeller geometry.

## A version of co-inference that matches the papers

The papers never run a fly connectome and a deep policy as two voters on the same actuator. They compose them in series, with a narrow interface. The composition that fits both the biology and the drone results is:

1. **Perception, conventional.** Pixels and IMU go through a state estimator or a small network, as in Swift. The output is optic flow, angular rate, and a coarse object or loom signal. de Croon’s observer is the version that refuses to pretend attitude is known at hover.

2. **Stabilizer, connectome.** HS, VS, H2, and haltere cells, with counts initialized from the graph and scales either frozen (Shiu, Yu) or trained per cell type (Lappalainen). Output is a corrective thrust and a corrective angular acceleration. An efference copy from the intended action suppresses this path during a voluntary turn, or the stabilizer will undo the decision.

3. **Goal, connectome and small.** EPG-like heading, FC2-like goal, PFL3-like comparison, left versus right. This block is not trained to maximize a heading-error reward (Lochner). It is a circuit with a setpoint.

4. **Valence, mushroom-body style.** Sparse sensory code, a dopamine-like channel, depression onto a few output units (Aso, Ardin). The output biases the goal or gates saccades. Sparse external reward uses something like Wei’s transition graph, or an ordinary value head that is *not* the flight graph. The critic in `policy.py` is already this kind of object. It should stay outside the connectome.

5. **Arbitration.** Descending clusters inhibit each other (Braun). Escape and landing override the stabilizer. Straight flight is the default when VES041-like suppression is high.

6. **Motor plant, conventional.** Pool the biological outputs into thrust and three moments (Namiki, and the current readout). A quadrotor inner loop, or a G&CNet with an estimated moment residual (Ferede), turns those into motor speeds. Divergence landing (Hagenaars) can be a parallel ventral reflex.

The experiment that would actually test co-inference, rather than rename a PPO policy, is an ablation across the three bargains in the table: frozen counts, type-level scales, and fully unlocked synapses, with the same tasks and the same motor readout. The drone papers say the unlocked run will look better in a mismatched sim and travel worse, unless the sim contains the measured noise and the measured moments.

## What the current code is already committed to

- Glutamate is inhibitory, and 0.275 mV is the starting scale. That is Shiu, applied outside the circuits Shiu validated. Frozen counts and one scale per transmitter class are now the training path. Unlocked synapses remain available and are not the default.
- HS and VS cells see optic flow, and that flow falls when airspeed falls. Halteres see angular rate only. That is the hover-unobservability result from de Croon, written as a gate rather than as a pixel observer.
- The issued roll and yaw are subtracted from the ipsilateral HS drive on the next step, and each HS cell receives a fixed fraction of the opposite HS and H2 activity. That is the efference copy and the bilateral course-control result, in linear form.
- Eight EPG wedges and eight FC2 wedges supply a heading bump and a goal bump. PFL3 adds the sine of their phase difference to roll and yaw. It is not a term in the reward. Menotaxis pays for staying alive and for progress along a world heading.
- A sparse Kenyon layer, one dopamine-like gate, and two outputs depress on a reward pulse and bias the goal bump. The PPO critic does not write into that layer.
- DNg02, where the subgraph contains it, sets thrust. Left-right steering descending cells set the turn. A lateral loom cue is a short roll-then-yaw pulse. A frontal cue drops thrust and inhibits the stabilizer. The hover spin penalty is not applied during that pulse.
- Four actions still leave the Crazyflie mixer classical. The plant was not retuned.

## What would still add value

These are the next changes that the papers support and that the present controller does not yet do. They are ordered by how much they would change a result, not by how biological they sound.

1. **Train the frozen hover until the vehicle stays up, with a value loss that can fit.** Four epochs of 128 steps left hover at about 55 steps and 0.7 m, with explained variance near zero. The KL limit is doing its job, so each update is small, and the critic is fitting returns of order 100 with a step that cannot catch them. Normalize the value targets, or give the critic enough updates that explained variance leaves zero, before judging the biology. A stabilizer that falls over cannot show whether PFL3 or the mushroom body helped.

2. **Run the three weight modes on the same three tasks.** Frozen, type-scale, and unlocked now share a readout and a checkpoint flag. The comparison is the actual co-inference experiment in the section above. Unlocked should be allowed to win in this plant and should be reported as the ablation, not as the model.

3. **Rebuild the flight subgraph with the new seeds.** The explicit compass and mushroom body run because the saved graph does not contain them. Rebuilding with the reserved one-hop budget puts EPG, FC2, PFL, Kenyon, DAN, MBON, DNp03, DNp06, DNp07, DNp11, DNa03, and DNg02 into the sparse matrix, so the learned scales touch those edges instead of only the hand-written module.

4. **Turn PFL3 from a continuous torque into a biased saccade.** Schnell and Mussells Pires describe long straight segments when the goal is ahead, and a saccade whose direction is biased otherwise. The code adds a turn command on every tick. That fights hover and is the tethered measurement again. A short banked pulse, released when the phase error crosses a threshold, is the flight strategy the papers describe.

5. **Put a small T4/T5 front end in front of HS and VS.** Matsliah and Schnell put direction-selective columns, split into ON and OFF, between the image and the tangential cells. The policy still receives flow that was computed from the state. A fixed columnar layer, or a few FlyVis-style type scales, is the perception half of the co-inference split. Until that exists, the connectome is not being asked to see.

6. **Replace the linear bilateral mix with the HS–H2 operation Pokusaeva measured.** The coupling buffer is a fraction of the opposite-side mean. The paper’s result is that the two eyes are not mirror images, and that the missing operation is electrical as well as chemical. If the stabilizer turns the wrong way under one-sided flow, this is the change to make, not a longer PPO run.

7. **Add the flight-state gain.** Octopamine raises HS and VS sensitivity and extends the speed range during flight, and it is required before DNp07 will respond to a frontal loom. The airspeed gate already shuts vision off at hover. The complementary piece is a gain that rises with airspeed, shared by the visual cells and the landing descending neurons, and labeled as a state, not as a synapse count.

8. **Split the mushroom body into two timescales.** One dopamine gate and two outputs are enough to show depression. Aso and Wei use separate compartments for approach and avoidance, and for a fast trace and a slow one. Menotaxis and loom currently share one plastic matrix. Two compartments would let an escape leave a short trace without erasing the heading the fly was holding.

9. **Feed the Crazyflie its missing moments, and leave the mixer alone.** Ferede’s gap was unmodeled roll, pitch, and yaw moment, estimated on board and given to the network as an input. That is the sim-to-real step once the simple body hovers. It does not belong inside the flight graph, and it is not a reason to retune the four-motor mix.

## Open points the papers leave on the table

- Flight EPG bumps need vision. A drone in a textureless room, or at hover, will lose both the biological compass and de Croon’s attitude estimate at the same time. The IMU is the prosthetic for that gap. It should be labeled as a prosthetic.
- Nobody has shown that PFL3’s comparison is the flight saccade generator. Schnell’s claim is anatomical and comparative. The first sim test is whether a PFL-style subtractor, driving roll as well as yaw, reproduces “long straight segments when aligned, biased saccades otherwise.”
- DNg02’s presynaptic visual partners are not settled. Wiring HS directly to a power pool is a hypothesis, not a result.
- Electrical synapses and octopamine are load-bearing in the lobula plate and are absent from the signed chemical graph.
- Male CNS body IDs and female FlyWire body IDs are different animals. Type-level projections are the currency that survives the transfer.
- NeuroMechFly does not fly. Using it as a plant would test walking controllers. The plant for this project is the Crazyflie task already in `muse/tasks`.

## Papers that are not in the folder

These were on the original list and are cited above where a downloaded paper depends on them. The PDFs are not in the repo.

- Borst, 2014, *Fly visual course control: behaviour, algorithms and circuits*, Nature Reviews Neuroscience. https://doi.org/10.1038/nrn3799
  The algorithmic account of the optomotor response, stripe fixation, and avoidance or landing, and the identification of T4/T5 as the elementary motion detectors. Schnell’s review supersedes it for circuitry and does not replace it for the classical stimulus-response curves.

- Kim, Rouault, Druckmann and Jayaraman, 2017, *Ring attractor dynamics in the Drosophila central brain*, Science. https://doi.org/10.1126/science.aal4835
  The physiological demonstration that the compass bump is a ring attractor: local excitation, global inhibition, and an optogenetic bump that the circuit then maintains. Hulse provides the wiring. Mussells Pires and Schnell assume this result.

- Modi, Shuai and Turner, 2020, *The Drosophila mushroom body: from architecture to algorithm in a learning circuit*, Annual Review of Neuroscience. https://doi.org/10.1146/annurev-neuro-080317-0621333
  The review that turns Aso’s compartments into the four operations used above: pattern separation, convergence onto output neurons, dopamine-gated plasticity, and multiple memory traces with different lifetimes. Free to read on the journal site. Not licensed for redistribution here.

- de Croon, De Wagter and Seidl, 2021, *Enhancing optical-flow-based control by learning visual appearance cues for flying robots*, Nature Machine Intelligence. https://doi.org/10.1038/s42256-020-00279-7
  Optic flow cannot separate distance from speed, and it is weakest in the direction of travel. They learn distance from appearance, with targets supplied by a stability-based estimator, and fly it on a small robot for landing and obstacle avoidance. This is the other genuine hybrid: a fixed insect law plus a learned module. de Croon 2022, which we do have, is the attitude half of the same program.

- de Croon, Dupeyroux, Fuller and Marshall, 2022, *Insect-inspired AI for autonomous robots*, Science Robotics. https://doi.org/10.1126/scirobotics.abl6334
  The argument that small drones should copy insect solutions because mass and power dominate, and that neuromorphic hardware still needs the insect algorithm rather than a scaled-down deep net. Useful as a framing essay. The TU Delft copy is personal-use only, so it is not in this folder.

## File index

| File | Paper | Role in the project |
| --- | --- | --- |
| `01_dorkenwald_2024_nature_adult_brain_wiring.pdf` | FlyWire whole brain | Sensory-to-descending tracing |
| `02_schlegel_2024_nature_whole_brain_annotation.pdf` | Cell types across brains | What may be frozen |
| `03_matsliah_2024_nature_visual_system_wiring.pdf` | Optic lobe parts list | Visual front end |
| `05_schnell_2026_trends_visually_guided_flight.pdf` | Flight-control review | The stack |
| `06_pokusaeva_2024_natcomms_optic_flow_course_control.pdf` | HS–H2 course control | Bilateral stabilizer |
| `08_hulse_2021_elife_central_complex_connectome.pdf` | Central-complex connectome | Goal-module parts |
| `09_mussells_pires_2024_nature_egocentric_steering.pdf` | PFL3 steering | The decision circuit |
| `10_aso_2014_elife_mushroom_body_architecture.pdf` | Mushroom-body logic | Reward architecture |
| `11_li_2020_elife_mushroom_body_connectome.pdf` | Mushroom-body synapses | Reward wiring to motors |
| `13_namiki_2022_biorxiv_flight_descending_neurons.pdf` | DNg02 population | Thrust code |
| `14_braun_2024_nature_descending_networks.pdf` | Descending recruitment | Arbitration |
| `15_lappalainen_2024_nature_connectome_constrained_networks.pdf` | FlyVis | Train scales, not edges |
| `16_shiu_2024_nature_computational_brain_model.pdf` | Whole-brain LIF | Count-as-weight baseline |
| `17_yu_2025_arxiv_biological_processing_units.pdf` | Larval BPU | Train only the ports |
| `18_wangchen_2023_biorxiv_neuromechfly_v2.pdf` | NeuroMechFly 2.0 | Modular closed loop |
| `19_ardin_2016_plos_mushroom_body_route_memory.pdf` | Route memory | A finished reward controller |
| `20_wei_2024_plos_sparse_reward_mushroom_body.pdf` | Sparse-reward MB | Terminal reward only |
| `21_lochner_2024_frontiers_rl_insect_navigation.pdf` | RL versus insect navigation | How not to write the reward |
| `23_decroon_2022_nature_optic_flow_attitude.pdf` | Optic-flow attitude | Vision inner loop |
| `25_hagenaars_2020_arxiv_neuromorphic_mav_landing.pdf` | Spiking landing | Tiny ventral reflex |
| `26_kaufmann_2023_nature_champion_drone_racing.pdf` | Swift | Perception / policy cut, sim-to-real |
| `27_ferede_2024_arxiv_end_to_end_quadcopter.pdf` | G&CNet | State to motors, moment residual |
