"""MDPath Tools --- :mod:`mdpath.mdapth_tools`
=============================
This module contains the command-line interface (CLI) functions for editing and visualizing the results of MDPath analysis.
All functions can be called from the command line after installation of the package.
"""

import os
import argparse
import pandas as pd
import json
from tqdm import tqdm
from collections import defaultdict
import pickle

from mdpath.src.structure import StructureCalculations
from mdpath.src.cluster import PatwayClustering
from mdpath.src.visualization import MDPathVisualize


def edit_3D_visualization_json():
    """Edit the 3D visualization JSONS to your visualization needs from the command line.

    This function provides a command-line interface (CLI) for editing 3D visualization JSON files.
    It supports various operations such as recoloring, scaling, and flatting the radius of the entries in the JSON file.
    It cann be called using 'mdpath_json_editor' after installation.

    Command-line inputs:
        -json (str): The path to the JSON file to edit for 3D visualization.

        -scale (float): The factor to multiply the radius of path cylinders with.

        -recolor (str): The path to the color file for 3D visualization colors.

        -flat (float): Sets every radius of path cylinders to the input value.

        -clusterscale (float): The maximum radius for the cluster-based scaling.


    Note: Only one operation can be performed at a time. If multiple operations are specified, an error will be displayed.

    Command-line usage:
        $ mdpath_json_editor -json <path_to_json_file> -scale <scaling_factor_float>

        $ mdpath_json_editor -json <path_to_json_file> -recolor <path_to_color_json_file>

        $ mdpath_json_editor -json <path_to_json_file> -flat <flat_radius_value_float>

        $ mdpath_json_editor -json <path_to_json_file> -clusterscale <scaling_factor_float>
    """

    parser = argparse.ArgumentParser(
        prog="mdpath_json_edit",
        description="Edit the 3D visualization JSONS to your visualization needs.",
        formatter_class=argparse.RawTextHelpFormatter,
    )
    parser.add_argument(
        "-json",
        dest="json",
        help="Json file to edit.",
        required=False,
        default=False,
    )
    parser.add_argument(
        "-scale",
        dest="scale",
        help="Factor to mutiply radius with",
        required=False,
        default=False,
    )
    parser.add_argument(
        "-recolor",
        dest="color",
        help="Color file for 3D visualization colors.",
        required=False,
        default=False,
    )
    parser.add_argument(
        "-flat",
        dest="flat",
        help="Sets every radius to the input value.",
        required=False,
        default=False,
    )

    parser.add_argument(
        "-clusterscale",
        dest="clusterscale",
        help="Input the maximum radius for the cluster based scaling.",
        required=False,
        default=False,
    )
    args = parser.parse_args()

    if args.color and not args.json:
        print("\033[1mRecoloring requires a valid -json to recolor.\033[0m")
        exit(1)

    if args.flat and args.scale:
        print("\033[1mOnly one of those operations can be performed.\033[0m")
        exit(1)

    if args.scale and args.clusterscale:
        print("\033[1mOnly one of those operations can be performed.\033[0m")
        exit(1)

    if args.clusterscale and args.flat:
        print("\033[1mOnly one of those operations can be performed.\033[0m")
        exit(1)

    # Recoloring
    if args.color and args.json:
        json_file = args.json
        color_file_path = args.color
        with open(color_file_path, "r") as color_file:
            colors = json.load(color_file)
        with open(json_file, "r") as file:
            data = json.load(file)
        cluster_colors = {}
        num_colors = len(colors)
        cluster_ids = {entry["clusterid"] for entry in data if "clusterid" in entry}
        for i, cluster_id in enumerate(cluster_ids):
            cluster_colors[cluster_id] = colors[i % num_colors]
        for entry in data:
            if "clusterid" in entry:
                clusterid = entry["clusterid"]
                if clusterid in cluster_colors:
                    entry["color"] = cluster_colors[clusterid]
        base, ext = os.path.splitext(json_file)
        new_file = f"{base}_recolored{ext}"
        with open(new_file, "w") as file:
            json.dump(data, file, indent=4)
        print(f"Saved the modified data with colors to {new_file}.")
        exit(0)
    # Scaling
    if args.scale and args.json and not args.flat and not args.clusterscale:
        json_file = args.json
        factor = float(args.scale)
        with open(json_file, "r") as file:
            data = json.load(file)
        for entry in data:
            if "radius" in entry:
                entry["radius"] *= factor
        base, ext = os.path.splitext(json_file)
        new_file = f"{base}_scaled_{factor}{ext}"
        with open(new_file, "w") as file:
            json.dump(data, file, indent=4)
        print("\033[1mSaved the modified data.\033[0m")
        exit(0)

    if not args.scale and args.json and args.flat and not args.clusterscale:
        json_file = args.json
        flat = float(args.flat)
        with open(json_file, "r") as file:
            data = json.load(file)
        for entry in data:
            if "radius" in entry:
                entry["radius"] = flat
        base, ext = os.path.splitext(json_file)
        new_file = f"{base}_flat_{flat}{ext}"
        with open(new_file, "w") as file:
            json.dump(data, file, indent=4)
        print("\033[1mSaved the modified data.\033[0m")
        exit(0)

    if not args.scale and not args.flat and args.json and args.clusterscale:
        json_file = args.json
        max_radius = float(args.clusterscale)
        with open(json_file, "r") as file:
            data = json.load(file)
        cluster_counts = defaultdict(int)
        for entry in data:
            cluster_counts[entry["clusterid"]] += 1
        max_clusterid = max(cluster_counts.keys())
        scaling_factors = {
            cid: (max_clusterid / cid) * max_radius for cid in cluster_counts
        }
        for entry in data:
            if "radius" in entry:
                clusterid = entry["clusterid"]
                if clusterid in scaling_factors:
                    entry["radius"] = scaling_factors[clusterid]

        base, ext = os.path.splitext(json_file)
        new_file = f"{base}_cluster_scaled_{max_radius}{ext}"
        with open(new_file, "w") as file:
            json.dump(data, file, indent=4)
        print("\033[1mSaved the modified data.\033[0m")
        exit(0)


def path_comparison():
    """Compare Pathways of different simulations.

    This function provides a command-line interface (CLI) for morphing the 3d visualization of a simulation to fit ontop of the coordinates of another simulatuion.
    This enables easy comparison of the pathways of different simulations.
    It cann be called using 'mdpath_compare' after installation.

    Command-line inputs:
        - atop (str): The path to the file containing the residue coordinates that are used as a template.

        - bcluster (str): The path to the file containing the cluster that is morphed ontop.


    Command-line usage:
        $ mdpath_compare -atop <path_to_atop_file> -bcluster <path_to_bcluster_file>
    """
    parser = argparse.ArgumentParser(
        prog="mdpath_compare",
        description="Compare Pathways of different simulations",
        formatter_class=argparse.RawTextHelpFormatter,
    )
    parser.add_argument(
        "-atop",
        dest="atop",
        help="residue_coordinates that are used as a template.",
        default=False,
    )
    parser.add_argument(
        "-bcluster",
        dest="bcluster",
        help="Cluster that is morphed.",
        default=False,
    )
    args = parser.parse_args()
    if args.atop and args.bcluster:
        with open(args.atop, "rb") as pkl_file:
            residue_coordinates_dict = pickle.load(pkl_file)
        with open(args.bcluster, "rb") as pkl_file:
            cluster_pathways_dict = pickle.load(pkl_file)
        updated_dict = MDPathVisualize.apply_backtracking(
            cluster_pathways_dict, residue_coordinates_dict
        )
        formatted_dict = MDPathVisualize.format_dict(updated_dict)
        with open("morphed_clusters_paths.json", "w") as json_file_2:
            json.dump(formatted_dict, json_file_2)
        exit(0)
    else:
        print(
            "Topology (residue_coordinates) and bcluster (cluster) are required and a json needed for comparing two simulations."
        )
        exit(1)


def multitraj_analysis():
    """
    Merge and analyze multiple trajectories.

    This function provides a command-line interface (CLI) for merging and analyzing multiple trajectories.
    It requires the topology file of the MD simulation and a list of multiple pathways from previous analysis.
    The function calculates various properties of the merged pathways, clusters them, and saves the results in JSON files.
    It cann be called using 'mdpath_multitraj' after installation.


    Command-line inputs:
        -top (str): Topology file of your MD simulation.

        -multitraj (list(str)): List of multiple pathways from previous analysis.

        -cpu (int): Amount of cores used in multiprocessing.(default: half of available cores)

        -closedist (float): Default distance for close residues.(default: 12.0)

    Command-line usage:
        $ mdpath_multitraj -top <path_to_topology_file> -multitraj <path_to_multitraj_file>
    """
    parser = argparse.ArgumentParser(
        prog="mdpath_multitraj",
        description="Merge and analyze multiple trajectories.",
        formatter_class=argparse.RawTextHelpFormatter,
    )
    parser.add_argument(
        "-top",
        dest="topology",
        help="Topology file of your MD simulation",
        required=False,
    )
    parser.add_argument(
        "-multitraj",
        dest="multitraj",
        help="List of multiple pathways from previous analysis.",
        default=False,
        nargs="+",
    )
    parser.add_argument(
        "-cpu",
        dest="num_parallel_processes",
        help="Amount of cores used in multiprocessing",
        default=(os.cpu_count() // 2),
    )
    parser.add_argument(
        "-closedist",
        dest="closedist",
        help="Default distance for close residues.",
        required=False,
        default=12.0,
    )
    args = parser.parse_args()
    num_parallel_processes = args.num_parallel_processes
    if args.multitraj and args.topology:
        merged_data = []
        topology = args.topology
        num_parallel_processes = int(num_parallel_processes)
        closedist = float(args.closedist)
        structure_calc = StructureCalculations(topology)
        for filepath in args.multitraj:
            with open(filepath, "rb") as file:
                data = pickle.load(file)
            merged_data.extend(data)
        df_close_res = structure_calc.calculate_residue_suroundings(closedist, "close")
        clustering = PatwayClustering(df_close_res, merged_data, num_parallel_processes)
        clusters = clustering.pathways_cluster()
        cluster_pathways_dict = {}
        for cluster_num, cluster_pathways in clusters.items():
            cluster_pathways_list = []
            for pathway_id in cluster_pathways:
                pathway = merged_data[pathway_id]
                cluster_pathways_list.append(pathway)
            cluster_pathways_dict[cluster_num] = cluster_pathways_list

        residue_coordinates_dict = MDPathVisualize.residue_CA_coordinates(
            topology, structure_calc.last_res_num
        )
        updated_dict = MDPathVisualize.apply_backtracking(
            cluster_pathways_dict, residue_coordinates_dict
        )
        formated_dict = MDPathVisualize.format_dict(updated_dict)
        with open("multitraj_clusters_paths.json", "w") as json_file:
            json.dump(formated_dict, json_file)
        path_properties = MDPathVisualize.precompute_path_properties(formated_dict)
        with open("multitraj_precomputed_clusters_paths.json", "w") as out_file:
            json.dump(path_properties, out_file, indent=4)
        quick_path_properties = MDPathVisualize.precompute_cluster_properties_quick(
            formated_dict
        )
        with open("multitraj_quick_precomputed_clusters_paths.json", "w") as out_file2:
            json.dump(quick_path_properties, out_file2, indent=4)
        print("\033[1mAnalyzed multiple trajectories.\033[0m")
        exit(0)
    else:
        print(
            "Topology and pathways are required for merging and analyzing multiple trajectories."
        )
        exit(1)


def gpcr_2D_vis():
    """
    Create a 2D Visualization of Paths through a GPCR using the Ballesteros-Weinstein-System for numbering(querries gpcrdb.org for numbering).

    This function provides a command-line interface (CLI) for creating a 2D visualization of paths through a GPCR.
    It queries gpcrdb.org for the Ballesteros-Weinstein-System numbering and assigns generic numbers to the protein atoms.
    Then a 2D visualization of the GPCR paths is created based on the updated cluster pathways and the specified cutoff percentage.

    Command-line inputs:
        -top (str): Topology file of your MD simulation

        -clust (str): Pickle file with cluster pathways dictionary

        -cut (float): Percentage of the top paths to visualize (default is 0 = all paths are drawn)

        -num (str): Path to write the numbered structure file to (default is "./numbered_structure.pdb")


    Note: This function requires access to the internet to query gpcrdb.org for the Ballesteros-Weinstein-System numbering.

    Example usage:
        $ mdpath_gpcr_image -top <path_to_topology_file> -clust <path_to_cluster_pathways.pickl> -cut <cutoff_float> -num <path_where_to_save_numberd_structure>
    """
    parser = argparse.ArgumentParser(
        prog="mdpath_gpcr",
        description="Create a 2D Visualization of Paths through a GPCR.",
        formatter_class=argparse.RawTextHelpFormatter,
    )
    parser.add_argument(
        "-top",
        dest="topology",
        help="Topology file of your MD simulation",
        required=False,
    )
    parser.add_argument(
        "-clust",
        dest="cluster_pathways",
        help="Pickle file with cluster pathways dict.",
        required=True,
    )
    parser.add_argument(
        "-cut",
        dest="cutoff",
        help="Percentage of the top paths to visualize.",
        default=0,
        required=False,
    )
    parser.add_argument(
        "-num",
        dest="numberd_structure",
        help="Path to write the numbered structure file to.",
        default="./numbered_structure.pdb",
        required=False,
    )
    args = parser.parse_args()
    if args.topology and args.cluster_pathways:
        args = parser.parse_args()
        topology = args.topology
        cluster_pathways_file = args.cluster_pathways
        cutoff_percentage = float(args.cutoff)
        numberd_structure = args.numberd_structure

        MDPathVisualize.remove_non_protein(topology, "./protein.pdb")
        MDPathVisualize.assign_generic_numbers(
            "./protein.pdb", output_file_path=numberd_structure
        )
        os.remove("./protein.pdb")
        with open(cluster_pathways_file, "rb") as f:
            cluster_pathways = pickle.load(f)
        generic_number_dict = MDPathVisualize.parse_pdb_and_create_dictionary(
            numberd_structure
        )
        updated_cluster_residues, no_genetic_numbers_found = (
            MDPathVisualize.assign_generic_numbers_paths(
                cluster_pathways, generic_number_dict
            )
        )
        MDPathVisualize.create_gpcr_2d_path_vis(
            updated_cluster_residues, cutoff_percentage=cutoff_percentage
        )
        exit(0)
    else:
        print(
            "Topology and cluster pathways are required for creating a 2D visualization of GPCR paths."
        )
        exit(1)


def spline():
    """
    Create a 3D Visualization of Paths through a protein using accurate spline representations.

    This function provides a command-line interface (CLI) for creating a 3D visualization of paths through a protein.
    It uses the pre-calculated cluster paths and recalculates them using accurate spline intrapolation.
    The output meshfiles can be used directly in Blender to accurately capture paths.

    Command-line inputs:
        -json (str): Json file of the MDPath analysis -> "quick_precomputed_clusters_paths"

    Example usage:
        $ mdpath_spline -json <path_to_json>
    """
    parser = argparse.ArgumentParser(
        prog="mdpath_spline",
        description="Create a 3D Spline-Visualization of Paths through a protein.",
        formatter_class=argparse.RawTextHelpFormatter,
    )
    parser.add_argument(
        "-json",
        dest="json",
        help="quick_precomputed_clusters_paths file of your MDPath analysis",
        required=True,
    )

    args = parser.parse_args()
    json_file = args.json
    MDPathVisualize.create_splines(json_file)


def confidence_spline():
    """Create a self-contained ChimeraX viewer of the top paths colored by
    multi-replica confidence.

    Builds ``confidence_paths_chimerax.py`` from the standard MDPath confidence
    outputs. The paths are drawn as spline tubes where colour encodes confidence
    (blue = high, red = low, or a colormap of your choice), thickness encodes how
    many paths share a connection (auto-scaled to the structure size), and hovering
    a path shows its confidence. The structure and geometry are embedded, so the
    output is a single file you drag onto a ChimeraX window. It can be called using
    'mdpath_confidence_spline' after installation. Run it again with -cmap and
    -vmin/-vcenter/-vmax to recolour or rescale the colour key of a finished run;
    nothing is recomputed.

    Command-line inputs:
        -paths (str): top_pathways.pkl from the MDPath analysis.

        -coords (str): residue_coordinates.pkl from the MDPath analysis.

        -conf (str): edge_confidence.csv from the MDPath analysis (-confidence run).

        -null (str): Optional edge_null_confidence.csv for null-aware hover text.

        -pdb (str): Structure the paths were computed on (default: first_frame.pdb).

        -top (int): Number of top paths to render (default: 25).

        -o (str): Output ChimeraX .py path (default: confidence_paths_chimerax.py).

        -radiusmin / -radiusmax (float): Override the auto-scaled tube radii (A).

        -scale (float): Multiplier on the auto-scaled tube radii (default: 1.0).

        -cmap (str): Matplotlib colormap of the tubes and the key (default: RdBu,
        blue = high, red = low). Add _r to reverse a map, e.g. RdBu_r or viridis_r.

        -vmin / -vcenter / -vmax (float): Values at the low end, middle and high end
        of the colour key (default: 2nd percentile, median and 98th percentile of
        the rendered confidences). Values outside the range take the end colours.

    Command-line usage:
        $ mdpath_confidence_spline -paths top_pathways.pkl -coords residue_coordinates.pkl -conf edge_confidence.csv

        $ mdpath_confidence_spline -paths top_pathways.pkl -coords residue_coordinates.pkl -conf edge_confidence.csv -cmap viridis -vmin 0 -vcenter 0.5 -vmax 1
    """
    from mdpath.src.path_confidence_viz import ConfidencePathVisualizer

    parser = argparse.ArgumentParser(
        prog="mdpath_confidence_spline",
        description="Self-contained ChimeraX viewer of paths colored by confidence.",
        formatter_class=argparse.RawTextHelpFormatter,
    )
    parser.add_argument("-paths", dest="paths", help="top_pathways.pkl", required=True)
    parser.add_argument(
        "-coords", dest="coords", help="residue_coordinates.pkl", required=True
    )
    parser.add_argument("-conf", dest="conf", help="edge_confidence.csv", required=True)
    parser.add_argument(
        "-null", dest="null", help="Optional edge_null_confidence.csv", default=None
    )
    parser.add_argument(
        "-pdb", dest="pdb", help="Structure file to embed.", default="first_frame.pdb"
    )
    parser.add_argument(
        "-top", dest="top", help="Number of top paths to render.", default=25
    )
    parser.add_argument(
        "-o",
        dest="out",
        help="Output ChimeraX .py.",
        default="confidence_paths_chimerax.py",
    )
    parser.add_argument(
        "-radiusmin",
        dest="radiusmin",
        help="Override min tube radius (A).",
        default=None,
    )
    parser.add_argument(
        "-radiusmax",
        dest="radiusmax",
        help="Override max tube radius (A).",
        default=None,
    )
    parser.add_argument(
        "-scale", dest="scale", help="Multiplier on auto-scaled radii.", default=1.0
    )
    parser.add_argument(
        "-cmap",
        dest="cmap",
        help="Matplotlib colormap of tubes and key (default RdBu: blue = high, "
        "red = low).\nAdd _r to reverse a map, e.g. RdBu_r or viridis_r.",
        default="RdBu",
    )
    parser.add_argument(
        "-vmin",
        dest="vmin",
        type=float,
        help="Value at the low end of the colour key (default: 2nd percentile).",
        default=None,
    )
    parser.add_argument(
        "-vcenter",
        dest="vcenter",
        type=float,
        help="Value at the middle colour of the key (default: median).",
        default=None,
    )
    parser.add_argument(
        "-vmax",
        dest="vmax",
        type=float,
        help="Value at the high end of the colour key (default: 98th percentile).",
        default=None,
    )
    args = parser.parse_args()

    with open(args.paths, "rb") as f:
        top_pathways = pickle.load(f)
    with open(args.coords, "rb") as f:
        residue_coordinates = pickle.load(f)
    edge_confidence_df = pd.read_csv(args.conf)
    edge_null_df = pd.read_csv(args.null) if args.null else None

    try:
        summary = ConfidencePathVisualizer.write_chimerax_script(
            top_pathways,
            residue_coordinates,
            edge_confidence_df,
            pdb_file=args.pdb,
            out_path=args.out,
            top_n=int(args.top),
            cmap_name=args.cmap,
            radius_min=None if args.radiusmin is None else float(args.radiusmin),
            radius_max=None if args.radiusmax is None else float(args.radiusmax),
            scale=float(args.scale),
            edge_null_df=edge_null_df,
            vmin=args.vmin,
            vcenter=args.vcenter,
            vmax=args.vmax,
        )
    except ValueError as exc:
        parser.error(str(exc))
    print(
        "\033[1mSaved {0} ({1} paths, tube radius {2:.2f}-{3:.2f} A, colour key "
        "vmin {4:.3f}, vcenter {5:.3f}, vmax {6:.3f}). "
        "Drag it onto a ChimeraX window.\033[0m".format(
            summary["out_path"],
            summary["paths"],
            summary["radius_min"],
            summary["radius_max"],
            summary["vmin"],
            summary["vcenter"],
            summary["vmax"],
        )
    )
    exit(0)


def domain_mi_analysis():
    """
    Analyze mutual information within and between protein domains.

    This function provides a command-line interface (CLI) for analyzing mutual information
    patterns in protein interaction networks, segmented by domains. It calculates both
    intra-domain MI (within domains) and inter-domain MI (between domain pairs).
    It can be called using 'mdpath_domain_mi' after installation.

    Command-line inputs:
        -graph (str): Path to the graph.pkl file containing the network (from main workflow)

        -config (str): Path to the config.csv file defining domain segmentation (use test example)

        -output (str): Path to save the results CSV file (default: './mi_analysis_results.csv')

    Command-line usage:
        $ mdpath_domain_mi -graph <path_to_graph.pkl> -config <path_to_config.csv>

        $ mdpath_domain_mi -graph <path_to_graph.pkl> -config <path_to_config.csv> -output <output_path>
    """
    parser = argparse.ArgumentParser(
        prog="mdpath_domain_mi",
        description="Analyze mutual information within and between protein domains.",
        formatter_class=argparse.RawTextHelpFormatter,
    )
    parser.add_argument(
        "-graph",
        dest="graph",
        help="Path to the graph.pkl file",
        required=True,
    )
    parser.add_argument(
        "-config",
        dest="config",
        help="Path to the config.csv file with domain definitions",
        required=True,
    )
    parser.add_argument(
        "-output",
        dest="output",
        help="Path to save the results CSV file",
        default="./mi_analysis_results.csv",
        required=False,
    )

    args = parser.parse_args()

    if not args.graph or not args.config:
        print("Both -graph and -config are required for domain MI analysis.")
        exit(1)

    print(f"Loading graph from {args.graph}...")
    with open(args.graph, "rb") as pkl_file:
        Graph = pickle.load(pkl_file)

    print(f"Loading domain configuration from {args.config}...")
    Segmentation = pd.read_csv(args.config)

    def parse_residue_range(residue_str):
        """Parse residue range string like '1-50' into tuple (1, 50)"""
        start, end = residue_str.split("-")
        return int(start), int(end)

    def get_residues_in_domain(domain_row):
        """Get list of residues for a given domain"""
        start, end = parse_residue_range(domain_row["Residues"])
        return list(range(start, end + 1))

    # Build for O(n) lookup
    res_to_domain = {}
    domains = {}
    for _, row in Segmentation.iterrows():
        domain_name = row["Domain"]
        residues = get_residues_in_domain(row)
        domains[domain_name] = residues
        for r in residues:
            res_to_domain[r] = domain_name

    print(f"\nLoaded {len(domains)} domains:")
    for domain, residues in domains.items():
        print(f"  {domain}: {len(residues)} residues ({min(residues)}-{max(residues)})")

    print("\nAnalyzing graph edges...")
    records = []
    for node1, node2, edge_data in tqdm(
        Graph.edges(data=True), desc="Processing edges"
    ):
        mi_value = edge_data.get("nmi", edge_data.get("mi", edge_data.get("weight")))
        domain1 = res_to_domain.get(node1)
        domain2 = res_to_domain.get(node2)
        if mi_value is None or domain1 is None or domain2 is None:
            continue
        if domain1 == domain2:
            records.append(("Intra-domain", domain1, domain1, mi_value))
        else:
            d1, d2 = sorted([domain1, domain2])
            records.append(("Inter-domain", d1, d2, mi_value))

    edges_df = pd.DataFrame(records, columns=["Type", "Domain1", "Domain2", "MI"])
    summary_df = (
        edges_df.groupby(["Type", "Domain1", "Domain2"])["MI"]
        .agg(Total_MI="sum", Average_MI="mean", Num_Edges="count")
        .reset_index()
    )

    print("\n" + "=" * 60)
    print("SUMMARY")
    print("=" * 60)
    print(summary_df.to_string(index=False))

    summary_df.to_csv(args.output, index=False)
    print(f"\n\033[1mResults saved to '{args.output}'\033[0m")
    exit(0)
