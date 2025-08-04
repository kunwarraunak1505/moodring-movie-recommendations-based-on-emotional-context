import pandas as pd
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# Sample movie data (replace with a larger dataset for real-world application)
movies = pd.DataFrame({
    'title': ['The Shawshank Redemption', 'The Dark Knight', 'Pulp Fiction', 'Forrest Gump', 'Inception'],
    'genre': ['Drama', 'Action', 'Crime', 'Drama', 'Sci-Fi'],
    'mood': ['Hopeful', 'Intense', 'Dark', 'Nostalgic', 'Mind-bending'],
    'description': ['A meticulous and gripping tale of wrongful imprisonment and enduring hope.',
                    'A superhero epic with stunning action sequences and a complex narrative.',
                    'A stylish and darkly comedic crime story with memorable characters.',
                    'A heartwarming and nostalgic journey through American history.',
                    'A mind-bending thriller that explores the nature of reality.']
})

# Sample user mood input (replace with a more sophisticated mood detection mechanism)
user_mood = "Feeling nostalgic and a bit melancholic today"

# Preprocess the movie descriptions
tfidf = TfidfVectorizer(stop_words='english')
tfidf_matrix = tfidf.fit_transform(movies['description'])

# Vectorize the user mood
user_mood_vector = tfidf.transform([user_mood])

# Calculate cosine similarity
cosine_similarities = cosine_similarity(user_mood_vector, tfidf_matrix)

# Get movie indices sorted by similarity
similar_movie_indices = np.argsort(cosine_similarities[0])[::-1]

# Recommend top 3 movies
print("Recommended Movies based on your mood:")
for i in similar_movie_indices[:3]:
    print(f"- {movies['title'][i]} ({movies['mood'][i]})")