import pandas as pd
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# Sample dataset
movies = {
    'Movie': [
        'Avatar',
        'Titanic',
        'Avengers',
        'Iron Man',
        'The Notebook',
        'Inception',
        'Interstellar',
        'The Dark Knight'
    ],
    'Genre': [
        'Action Adventure Sci-Fi',
        'Romance Drama',
        'Action Superhero Adventure',
        'Action Superhero',
        'Romance Drama',
        'Sci-Fi Thriller',
        'Sci-Fi Adventure',
        'Action Crime Thriller'
    ]
}

df = pd.DataFrame(movies)

# Convert text into vectors
cv = CountVectorizer()
vectors = cv.fit_transform(df['Genre'])

# Calculate similarity
similarity = cosine_similarity(vectors)

# Recommendation function
def recommend(movie_name):
    if movie_name not in df['Movie'].values:
        print("Movie not found!")
        return

    index = df[df['Movie'] == movie_name].index[0]

    distances = list(enumerate(similarity[index]))
    distances = sorted(distances, key=lambda x: x[1], reverse=True)

    print(f"\nRecommended movies for '{movie_name}':\n")

    count = 0
    for i in distances[1:]:
        print(df.iloc[i[0]].Movie)
        count += 1
        if count == 5:
            break

# User input
movie = input("Enter a movie name: ")
recommend(movie)