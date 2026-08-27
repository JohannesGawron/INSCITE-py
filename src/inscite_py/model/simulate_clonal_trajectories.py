import polars as pl
from pathlib import Path
import re
import numpy as np
import get_A_matrix
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import jax.numpy as jnp
import jax
from jax.scipy.stats import binom
from scipy.optimize import minimize
import plot_fish
import scipy
jax.config.update('jax_enable_x64', True)

# Set random seed for reproducibility
# np.random.seed(33)

df_alt_file = '/cluster/work/bewi/members/jgawron/INTeRCePT/pipeline_output/mondrian/libraries/GFB-14191/dna/variants/demultiplexed/GFB-14191.filtered.0_variants_RD.csv'
df_dp_file = '/cluster/work/bewi/members/jgawron/INTeRCePT/pipeline_output/mondrian/libraries/GFB-14191/dna/variants/demultiplexed/GFB-14191.filtered.0_variants_DP.csv'
cell_assignments_file = '/cluster/work/bewi/members/jgawron/INTeRCePT/pipeline_output/mondrian/patients/PID2236/G2022_498/GFB-14191/COMPASS/PID2236.G2022_498.GFB-14191.genes.COMPASS_cellAssignments.tsv'
copy_numbers_file = '/cluster/work/bewi/members/jgawron/INTeRCePT/pipeline_output/mondrian/patients/PID2236/G2022_498/GFB-14191/dna/read_depth/PID2236.G2022_498.GFB-14191.read_depths_COMPASS_clustering_denoised_pseudobulk.clonal_copy_numbers.csv'
region_name_file = '/cluster/work/bewi/members/jgawron/INTeRCePT/pipeline_output/mondrian/patients/PID2236/G2022_498/GFB-14191/dna/variants/PID2236.G2022_498.GFB-14191.variants.pvalue.csv'
cappseq_dir = '/cluster/work/bewi/members/jgawron/INTeRCePT/analyses/cappseq/'
use_fixed_initial_conditions = False
new_subclones = True
prediction_lag = 5
if prediction_lag<0:
    raise ValueError("Prediction lag must be a non-negative integer.")

cappseq_depths, _, _, _, _, _, _, _  = plot_fish.preprocessing(
        cappseq_dir,
        df_alt_file,
        df_dp_file,
        cell_assignments_file,
        copy_numbers_file,
        region_name_file
        )

cappseq_depths = cappseq_depths[~np.isnan(cappseq_depths)].flatten()

# plt.hist(cappseq_depths, bins=50, edgecolor='black', alpha=0.7)
# plt.xlabel('Allele Count')
# plt.ylabel('Frequency')
# plt.title('Distribution of Allele Counts')

# # Compute expected value and variance
expected_value = np.mean(cappseq_depths)
variance = np.var(cappseq_depths)

# plt.axvline(expected_value, color='r', linestyle='--', linewidth=2, label=f'Mean: {expected_value:.2f}')
# plt.text(0.95, 0.95, f'Expected Value: {expected_value:.2f}\nVariance: {variance:.2f}\nE-V: {expected_value-variance:.2f}',
#          transform=plt.gca().transAxes, verticalalignment='top', horizontalalignment='right',
#          bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))
# plt.legend()
# plt.tight_layout()
# plt.savefig(f'{cappseq_dir}/allele_count_distribution.png', dpi=150)
# plt.close()

# print(f"Allele count statistics:")
# print(f"Expected Value: {expected_value:.4f}")
# print(f"Variance: {variance:.4f}")
# print(f"Expected Value - Variance: {expected_value - variance:.4f}")

## The varinance is much higher than the expected count, and we will account for this in our simulations using a negative-binomial distribution.

# We will use the method of moment for a rough fit of a negative binomial to the cappseq read depth data:
p = expected_value/variance
n = expected_value**2/(variance-expected_value)



seed = np.random.randint(0, 2**32 - 1)
# seed = 1440308415
np.random.seed(seed)

plot = False
# Flag to control optimization mode:
# True: Optimize fitness values and initial conditions using growth model
# False: Optimize clone frequencies independently for each time point
use_fitness_model = True

cappseq_depths, cappseq_supporting_reads, cappseq_vafs, pseudotime_points, n_clones, all_variants, alt_allele_matrix, allele_count_matrix   = plot_fish.preprocessing(
    cappseq_dir,
    df_alt_file,
    df_dp_file,
    cell_assignments_file,
    copy_numbers_file,
    region_name_file
)

# Check if there are any non-NaN values in column 1 that are not equal to 2
# If False, all values in column 1 are either NaN or 2
has_other_values = np.any((~np.isnan(allele_count_matrix[:, 1].to_numpy())) & (allele_count_matrix[:, 1].to_numpy() != 2))




n_variants_simulated = 30
n_clones_simulated = 10## Including the healthy cell population
pseudotime_points = 10

allele_count_matrix_simulated = np.random.poisson(lam=2, size=(n_variants_simulated, n_clones_simulated-1))
allele_count_matrix_simulated = np.column_stack([np.full(n_variants_simulated, 2), allele_count_matrix_simulated])

# #####DEBUGGING#####
# allele_count_matrix_simulated = np.full((n_variants_simulated, n_clones_simulated), 2)

# Sample alt allele counts, bounded by total allele counts
alt_allele_matrix_simulated = np.zeros_like(allele_count_matrix_simulated)
for i in range(allele_count_matrix_simulated.shape[0]):
    for j in range(allele_count_matrix_simulated.shape[1]):
        total_alleles = allele_count_matrix_simulated[i, j]
        # Sample from binomial distribution with p=0.5 as a default
        alt_allele_matrix_simulated[i, j] = np.random.randint(0, total_alleles + 1)

# #####DEBUGGING#####
# alt_allele_matrix_simulated = np.zeros_like(allele_count_matrix_simulated)
# for i in range(10):
#     alt_allele_matrix_simulated[i, 1] = 1
# for i in range(20, 30):
#     alt_allele_matrix_simulated[i, 2] = 1
# for i in range(10, 30):
#     alt_allele_matrix_simulated[i, 3] = 1

variants = [f'variant_{i}' for i in range(n_variants_simulated)]
alt_allele_matrix_simulated = pl.DataFrame(alt_allele_matrix_simulated).with_columns(pl.Series("variant", variants)).select(["variant"] + [col for col in pl.DataFrame(alt_allele_matrix_simulated).columns])
allele_count_matrix_simulated = pl.DataFrame(allele_count_matrix_simulated).with_columns(pl.Series("variant", variants)).select(["variant"] + [col for col in pl.DataFrame(allele_count_matrix_simulated).columns])


# Sample random fitness values for all clones
fitness_values = np.random.normal(1, 0.02, size=n_clones_simulated)
fitness_values[0] = 1.0  # Normal clone has neutral fitness
# Set the fitness values manually instead
fitness_values[1] = 0.97
fitness_values[2] = 0.98
fitness_values[3] = 0.975
fitness_values[4] = 0.97
fitness_values[5] = 0.975

fitness_values[6] = 1.1


resolution = 20 #To simplify the simulation, time is discretised. between each time points, there will be resolution many increments.
interval_boundaries = (pseudotime_points-1)*resolution


# Initialize arrays to store clonal fractions over time
clonal_fractions = np.zeros((n_clones_simulated, interval_boundaries+1))

if not new_subclones:
    clone_first_appearance = np.array([int(0)] * (n_clones_simulated))
else:
    clone_first_appearance = np.random.randint(0, interval_boundaries, size=n_clones_simulated)

# Ensure at least 3 clones (besides normal) appear at time 0
if not np.any(clone_first_appearance[1:] == 0):
#    random_clone = np.random.randint(1, n_clones_simulated, size = 3)
#    clone_first_appearance[random_clone] = 0

    clone_first_appearance[1] = 0
    clone_first_appearance[2] = 0
    clone_first_appearance[3] = 0
    clone_first_appearance[4] = 0
    clone_first_appearance[5] = 0

clone_first_appearance[6] = 6 * resolution

# Ensure the healthy clone has appeared as time point zero:
clone_first_appearance[0] = 0
print(f"Clone's first appearance interval boundaries: {clone_first_appearance}")
print(f'Fitness values: {fitness_values}')

# Small frequency for newly appearing clones
initial_clone_frequency = 1e-3


# Sample initial fractions from flat Dirichlet for clones that appear at time 0
clones_at_time_0 = np.where(clone_first_appearance == 0)[0]
n_clones_at_time_0 = len(clones_at_time_0)

# Sample from symmetric Dirichlet distribution (flat prior)
# Create alpha parameters that strongly favor clone 0
alpha = np.ones(n_clones_at_time_0)
# Find index of clone 0 in clones_at_time_0
clone_0_idx = np.where(clones_at_time_0 == 0)[0][0]
# Set high alpha for clone 0 to favor it (higher alpha = higher expected fraction and lower variance)
expected_fraction = 0.8
alpha[clone_0_idx] = (expected_fraction*(n_clones_at_time_0-1))/(1-expected_fraction)  # This ensures the expected fraction. Variance can be decreased by scaling up the vector alpha by the factor v.
v = 2
alpha = v* alpha
initial_fractions_dirichlet = np.random.dirichlet(alpha)

# Set initial fractions for all clones
initial_fractions = np.zeros(n_clones_simulated)

#### Sample initial fractions 
initial_fractions[clones_at_time_0] = initial_fractions_dirichlet

#### Set initial fractions manually
# initial_fractions[0] = 0.9
# initial_fractions[1] = 0.002
# initial_fractions[2] = 0.097
# initial_fractions[3] = 0.001


# Set first time point
clonal_fractions[:,0] = initial_fractions

print(clonal_fractions)

# Get sorted unique appearance times for interval processing
sorted_appearance_times = np.sort(np.unique(clone_first_appearance))

# Add the final boundary to process all intervals including the last one
interval_boundaries_list = np.append(sorted_appearance_times, interval_boundaries)

# Run forward simulation for each interval
for interval_idx in range(len(interval_boundaries_list) - 1):
    start_boundary = interval_boundaries_list[interval_idx]
    end_boundary = interval_boundaries_list[interval_idx + 1]


        
    # Determine which clones are active (have appeared)
    active_clones = clone_first_appearance <= start_boundary
        
    # Get fitness values for active clones only
    active_fitness = fitness_values.copy()
    active_fitness = active_fitness[active_clones]
    
    start_fractions = clonal_fractions[:,start_boundary].copy()

    # Update fractions for newly appearing clones at this boundary
    newly_appearing_clones = clone_first_appearance == start_boundary
    if np.any(newly_appearing_clones) and start_boundary != 0:

        # Add initial frequency for newly appearing clones
        start_fractions[newly_appearing_clones] = initial_clone_frequency

        # Renormalize so fractions sum to 1
        start_fractions = start_fractions / np.sum(start_fractions)


    start_fractions = start_fractions[active_clones]
    # Run forward simulation for this interval
    n_steps = end_boundary - start_boundary
    predicted_fractions = plot_fish.predict_clonal_fraction_timepoints(
        jnp.log(active_fitness[1:]),
        jnp.array(range(n_steps+1)),
        start_fractions,
    )

    # Store results
    for step in range(n_steps+1):
        time_idx = start_boundary + step

        clonal_fractions[active_clones, time_idx] = predicted_fractions[:,step]
print(f"Clonal fractions: {clonal_fractions}")

plt.figure(figsize=(10, 6))
colors = plt.rcParams['axes.prop_cycle'].by_key()['color']
shifted_colors = colors[-1:] + colors[:-1]
plt.gca().set_prop_cycle(color=shifted_colors)
labels = [f"Clone {i}" for i in range(clonal_fractions.shape[0])]
labels[0] = "Healthy Cells"

plt.stackplot(range(interval_boundaries+1), clonal_fractions, labels=labels, baseline='sym')
# Shift y-axis labels to start at 0 while maintaining symmetric baseline appearance
current_ylim = plt.ylim()
# Create custom tick labels that start from 0
y_ticks = plt.yticks()[0]
shifted_labels = [f'{abs(tick - current_ylim[0]):.2f}' if tick >= current_ylim[0] else '' for tick in y_ticks]
plt.yticks(y_ticks, shifted_labels)
plt.xticks(
    [i * resolution for i in range(0, pseudotime_points, 2)],
    [str(i) for i in range(0, pseudotime_points, 2)]
)
plt.title("Simulated clonal trajectories (with healthy cells)", fontsize=18, fontweight='semibold', pad=10, color='#1D3557')
plt.xlabel("Pseudotime", fontsize=16, fontweight='semibold', labelpad=10, color='#1D3557')
plt.ylabel("Relative Abundance", fontsize=16, fontweight='semibold', labelpad=10, color='#1D3557')
plt.legend(loc='center left', bbox_to_anchor=(1, 0.5), prop={'size': 14, 'weight': 'semibold'}, labelcolor='#1D3557')
plt.tick_params(axis='both', which='major', labelsize=14)
plt.gca().xaxis.label.set_size(16)
plt.gca().yaxis.label.set_size(16)
plt.gca().title.set_size(18)

plt.tight_layout()
plt.savefig('/cluster/work/bewi/members/jgawron/INTeRCePT/analyses/cappseq/simulated_fish_plot.png', dpi=300)

print(f"Random seed: {seed}")



plot_fish.plot_fish(
    fish_plot_path = '/cluster/work/bewi/members/jgawron/INTeRCePT/analyses/cappseq/simulated_fish_plot_no_healthy.png',
    times = jnp.linspace(0, pseudotime_points-1, interval_boundaries+1),
    predicted_fractions = clonal_fractions,
    n_clones = n_clones_simulated,
    title = "Simulated clonal trajectories (no healthy cells)"
)
    

# # Plot fish plot without the healthy clone (clone 0)
# plt.figure(figsize=(10, 6))
# plt.stackplot(
#     range(interval_boundaries+1), 
#     clonal_fractions[1:], 
#     labels=[f"Clone {i+1}" for i in range(clonal_fractions.shape[0]-1)],
#     baseline='sym'
# )
# current_ylim = plt.ylim()
# # Create custom tick labels that start from 0
# y_ticks = plt.yticks()[0]
# shifted_labels = [f'{abs(tick - current_ylim[0]):.2f}' if tick >= current_ylim[0] else '' for tick in y_ticks]
# plt.yticks(y_ticks, shifted_labels)
# plt.xticks(
#     [i * resolution for i in range(0, pseudotime_points, 2)],
#     [str(i) for i in range(0, pseudotime_points, 2)]
# )
# shifted_labels = [f'{abs(tick - current_ylim[0]):.2f}' if tick >= current_ylim[0] else '' for tick in y_ticks]
# plt.yticks(y_ticks, shifted_labels)
# plt.xticks(
#     [i * resolution for i in range(0, pseudotime_points, 2)],
#     [str(i) for i in range(0, pseudotime_points, 2)]
# )
# plt.title(f"Simulated clonal trajectories (no healthy cells)", fontsize=18, fontweight='semibold', pad=10, color='#1D3557')
# plt.xlabel("Pseudotime", fontsize=16, fontweight='semibold', labelpad=10, color='#1D3557')
# # Get default color cycle and shift by 1 to match clone indices
# plt.ylabel("Relative Abundance", fontsize=16, fontweight='semibold', labelpad=10, color='#1D3557')
# plt.legend(loc='center left', bbox_to_anchor=(1, 0.5), prop={'size': 14, 'weight': 'semibold'}, labelcolor='#1D3557')

# plt.tick_params(axis='both', which='major', labelsize=14)
# plt.gca().xaxis.label.set_size(16)
# plt.gca().yaxis.label.set_size(16)
# plt.gca().title.set_size(18)

# plt.tight_layout()
# plt.savefig('/cluster/work/bewi/members/jgawron/INTeRCePT/analyses/cappseq/simulated_fish_plot_no_healthy.png', dpi=300)


# Compute expected VAF for each variant at each pseudotime point
# VAF for a variant in a clone = (alt alleles) / (total alleles)
# Expected VAF at time t = sum over clones of (clone_fraction[t] * VAF_in_clone)

# Sample pseudotime points evenly across the interval boundaries
sampled_pseudotime_indices = jnp.array(range(pseudotime_points))*resolution
print(sampled_pseudotime_indices)


simulated_expected_vafs = plot_fish.compute_expected_cappseq_VAF(alt_allele_matrix_simulated, allele_count_matrix_simulated, clonal_fractions[:,sampled_pseudotime_indices])

# Sample sequencing depths from negative binomial distribution
# Using the fitted parameters n and p from earlier
# Shape: (n_variants_simulated, pseudotime_points)
cappseq_depths_simulated = jnp.array(np.random.negative_binomial(
    n=n, 
    p=p, 
    size=simulated_expected_vafs.shape
))

# Sample supporting reads from binomial distribution
# n = sequencing depth, p = expected VAF for each variant/timepoint
cappseq_supporting_reads_simulated = jnp.array([
    np.random.binomial(n, prob) 
    for n, prob in zip(cappseq_depths_simulated.flatten(), simulated_expected_vafs.flatten())
]).reshape(simulated_expected_vafs.shape)


cappseq_vafs_simulated = cappseq_supporting_reads_simulated / cappseq_depths_simulated

if use_fixed_initial_conditions:
    fixed_ic = clonal_fractions[:,0]
else:
    fixed_ic = None

if new_subclones:
    # Remove columns from allele matrices for clones that don't appear at time 0
    selected_cols = [allele_count_matrix_simulated.columns[0]] + [allele_count_matrix_simulated.columns[c+1] for c in clones_at_time_0]
    allele_count_matrix_simulated = allele_count_matrix_simulated.select(selected_cols)
    alt_allele_matrix_simulated = alt_allele_matrix_simulated.select(selected_cols)
    print(f'Clones at time 0: {clones_at_time_0}')
    print(f'Columns of sliced dataframe: {selected_cols}')
    print(f'Number of clones that are there at time point 0: {len(clones_at_time_0)}')
    print(f'clonal structure that is taken into account by the model: {allele_count_matrix_simulated.shape}')





plot_fish.run_model(
        use_fitness_model=use_fitness_model,
        cappseq_supporting_reads=cappseq_supporting_reads_simulated[:, :-prediction_lag] if prediction_lag!= 0 else cappseq_supporting_reads_simulated,
        cappseq_depths=cappseq_depths_simulated[:, :-prediction_lag] if prediction_lag!= 0 else cappseq_depths_simulated,
        alt_allele_matrix=alt_allele_matrix_simulated,
        allele_count_matrix=allele_count_matrix_simulated,
        pseudotime_points=sampled_pseudotime_indices[:-prediction_lag]/20 if prediction_lag!= 0 else sampled_pseudotime_indices/20,
        cappseq_vafs=cappseq_vafs_simulated[:, :-prediction_lag] if prediction_lag!= 0 else cappseq_vafs_simulated,
        fixed_ic=fixed_ic,
        fish_plot_path='/cluster/work/bewi/members/jgawron/INTeRCePT/analyses/cappseq/fish_plot_reconstructed.png',
        vaf_deviations_path='/cluster/work/bewi/members/jgawron/INTeRCePT/analyses/cappseq/vaf_deviations_boxplot_reconstructed.png',
        random_seed=42,
        n_restarts=10,
        predict = prediction_lag
    )
