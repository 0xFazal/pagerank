# PageRank

Implementation of the **PageRank algorithm**.

PageRank is the algorithm that powered the original Google Search, changing how the world accesses information. It models the web as a graph of links and uses probability to determine which pages are most "important."

---

## Concepts

This project reinforces several foundational AI/ML topics:

- **Graph Theory**: representing the web as a network of nodes and edges.  
- **Markov Chains**: modeling the behavior of a "random surfer."  
- **Probability Distributions**: tracking page ranks as probability weights.  
- **Iterative Convergence**: repeatedly updating until reaching stability.  

---

## How It Works

Two approaches are implemented:

1. **Sampling**: 

![random-surfer](img/random-surfer.png)

It starts by choosing a page at random, and then, for each additional sample we’d like to generate, chooses a link from the current page at random with probability d, and chooses any page at random with probability 1 - d. If we keep track of how many times each page has shown up as a sample, we can treat the proportion of states that were on a given page as its PageRank.

2. **Iteration**:

![iterative](img/iterative.png)

It starts by assuming the PageRank of every page is 1 / NumOfPages (i.e., equally likely to be on any page). Then, use the above formula to calculate new PageRank values for each page, based on the previous PageRank values. If we keep repeating this process, calculating a new set of PageRank values for each page based on the previous set of PageRank values, eventually the PageRank values will converge (i.e., not change by more than a small threshold with each iteration).

Both approaches should produce similar results.

---

## Usage

Run the program with a directory containing `.html` files representing a small web:

```bash
git clone <repo_url>
cd pagerank
source venv/bin/activate
python3 -m venv venv
pip install -r requirements.txt
python3 pagerank.py corpus{0/1/2}
```
