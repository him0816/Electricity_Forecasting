import pandas as pd

def explore():
    df = pd.read_csv('data/india_monthly_electricity.csv')
    print("Unique Categories:", df['Category'].unique())
    print("Unique Subcategories:", df['Subcategory'].unique())
    print("Unique Variables:", df['Variable'].unique())
    print("Unique Units:", df['Unit'].unique())

    # Check for 'Demand' or 'Consumption' related terms
    potential_targets = df[df['Variable'].str.contains('Demand|Consumption|Generation', case=False, na=False)]
    print("\nPotential Target Variables:")
    print(potential_targets[['Category', 'Subcategory', 'Variable', 'Unit']].drop_duplicates())

if __name__ == "__main__":
    explore()
