import os
import re
import sys
import numpy as np
from collections import Counter

DAMPING = 0.85
SAMPLES = 10000


def main():
    if len(sys.argv) != 2:
        sys.exit("Usage: python pagerank.py corpus")
    corpus = crawl(sys.argv[1])

    ranks = sample_pagerank(corpus, DAMPING, SAMPLES)
    print(f"PageRank Results from Sampling (n = {SAMPLES})")
    for page in sorted(ranks):
        print(f"  {page}: {ranks[page]:.4f}")
    ranks = iterate_pagerank(corpus, DAMPING)
    print(f"PageRank Results from Iteration")
    for page in sorted(ranks):
        print(f"  {page}: {ranks[page]:.4f}")


def crawl(directory):
    """
    Parse a directory of HTML pages and check for links to other pages.
    Return a dictionary where each key is a page, and values are
    a list of all other pages in the corpus that are linked to by the page.
    """
    pages = dict()

    # Extract all links from HTML files
    for filename in os.listdir(directory):
        if not filename.endswith(".html"):
            continue
        with open(os.path.join(directory, filename)) as f:
            contents = f.read()
            links = re.findall(r"<a\s+(?:[^>]*?)href=\"([^\"]*)\"", contents)
            pages[filename] = set(links) - {filename}

    # Only include links to other pages in the corpus
    for filename in pages:
        pages[filename] = set(
            link for link in pages[filename]
            if link in pages
        )

    return pages


def transition_model(corpus, page, damping_factor):
    """
    Return a probability distribution over which page to visit next,
    given a current page.

    With probability `damping_factor`, choose a link at random
    linked to by `page`. With probability `1 - damping_factor`, choose
    a link at random chosen from all pages in the corpus.
    """
    dist = Counter()
    linked_pages = corpus[page]
    linked_pages_len = len(linked_pages)
    corpus_len = len(corpus)
    for linked_page in linked_pages:
        dist[linked_page] += damping_factor / linked_pages_len

    divisor = (1 - damping_factor)
    if not linked_pages:
        divisor = 1
    for page_name in corpus:
        dist[page_name] += divisor / corpus_len
    return dist


def sample_pagerank(corpus, damping_factor, n):
    """
    Return PageRank values for each page by sampling `n` pages
    according to transition model, starting with a page at random.

    Return a dictionary where keys are page names, and values are
    their estimated PageRank value (a value between 0 and 1). All
    PageRank values should sum to 1.
    """
    page_visits = Counter()
    next_pages = list(corpus.keys())
    random_page = np.random.choice(next_pages)
    prev_samples = transition_model(corpus, random_page, damping_factor)
    for _ in range(n):
        visited_page = np.random.choice(a=list(prev_samples.keys()), p=list(prev_samples.values()))
        page_visits[visited_page] += 1
        prev_samples = transition_model(corpus, visited_page, damping_factor)

    return {k: v/n for k, v in page_visits.items()}


def iterate_pagerank(corpus, damping_factor):
    """
    Return PageRank values for each page by iteratively updating
    PageRank values until convergence.

    Return a dictionary where keys are page names, and values are
    their estimated PageRank value (a value between 0 and 1). All
    PageRank values should sum to 1.
    """
    page_ranks = {}
    corpus_len = len(corpus)
    incoming_pages = {}
    for page, linked_pages in corpus.items():
        # Page with no links should have one link for every page in the corpus (including itself).
        if len(linked_pages) == 0:
            linked_pages = set(corpus.keys())
            corpus[page] = linked_pages
        page_ranks[page] = 1 / corpus_len
        for linked_page in linked_pages:
            if linked_page not in incoming_pages:
                incoming_pages[linked_page] = set()
            incoming_pages[linked_page].add(page)

    base = (1 - damping_factor) / corpus_len
    tmp_page_ranks = page_ranks.copy()

    converged = False
    while not converged:
        for page in corpus:
            if page in incoming_pages:
                cur_sum = 0
                for incoming_page in incoming_pages[page]:
                    cur_sum += page_ranks[incoming_page] / len(corpus[incoming_page])
                new_rank = base + damping_factor * cur_sum
                tmp_page_ranks[page] = new_rank
                if abs(tmp_page_ranks[page] - page_ranks[page]) > 0.001:
                    converged = False
                else:
                    converged = True                
                
        page_ranks = tmp_page_ranks.copy()
    return page_ranks


if __name__ == "__main__":
    main()
