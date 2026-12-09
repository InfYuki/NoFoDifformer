"""Run the maintained node classifier from the repository root."""

from scripts.train import get_graph_fourier_basis_from_edges, main, main_worker


if __name__ == "__main__":
    main()
