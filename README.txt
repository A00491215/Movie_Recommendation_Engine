Movie Recommendation Engine
===========================

How to run the program:
1. Ensure you have Python installed.
2. Install dependencies:
   pip install pandas numpy scikit-learn
3. Place 'u.item' in the same directory as the script.
4. Run the script:
   python Krushi_Mistry_movie_recommendation_engine.py
5. Enter up to 5 movie titles when prompted, or press Enter to use default examples.

Algorithm:
The program uses Content-Based Filtering. It represents each movie as a vector of binary genre flags. 
It calculates the Cosine Similarity between these vectors to find movies that share similar genre profiles 
with the input movies.

Assumptions:
- The user provides movie titles that exist in the MovieLens 100k dataset.
- Titles should ideally include the year (e.g., "Toy Story (1995)") for better matching.
- Recommendations are based purely on genre similarity.

Limitations:
- Does not consider user ratings or popularity.
- Only uses the 19 genre categories for similarity.
- Requires exact or near-exact string matches for titles.

Example input/output:
Input: Toy Story (1995), Star Wars (1977)

Output:
Movie: Empire Strikes Back, The (1980)
Similarity: 0.89
Reason: Shares genres Action, Adventure, Sci-Fi with Star Wars (1977)
...
