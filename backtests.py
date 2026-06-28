"""
backtests.py
============
Retrospective validation datasets and runner for the World Cup forecasting model.

Reproduces the validation tables in the paper:
  - In-sample tuning set (2002-2022)
  - Out-of-sample held-out set (1986-1998; no priors -> pedigree backbone)

Feature tuple per team: (xGF, xGA, GF, GA, star, value_m_or_pedigree, rank_pos, gk)
  - For modern tournaments (>=1994 here we use full priors): index 5 = squad value (m),
    index 6 = FIFA ranking position.
  - For pre-1994 tournaments (has_priors=False): index 6 holds a 1-10 pedigree rating
    that absorbs the rank+value prior weight; index 5 is unused (set to 0).

xG figures for pre-tracking tournaments are estimates from documented shot volume and
territorial dominance (see paper, Section 2). Knockout results are NEVER used as inputs.

Usage:
    python backtests.py            # runs all backtests, prints champion ranks
"""

from worldcup_model import simulate, WEIGHTS

# (xGF, xGA, GF, GA, star, value_m, rank_pos, gk)  -- modern, full priors
TOURNAMENTS_MODERN = {
    "2002": ("Brazil", {
        "Germany": (5.0,1.0,11,1,4,0,11,8),"Paraguay": (3.0,3.0,6,6,2,0,15,6),
        "England": (3.0,1.5,4,1,3,0,10,7),"Denmark": (3.5,2.5,5,2,2,0,20,5),
        "Sweden": (3.5,3.0,4,3,2,0,17,5),"Senegal": (4.0,3.5,5,4,3,0,42,4),
        "Spain": (5.0,2.5,9,4,3,0,7,6),"Ireland": (3.5,2.5,5,2,2,0,16,5),
        "Brazil": (6.5,2.0,11,3,5,0,2,7),"Belgium": (4.0,3.0,6,5,2,0,28,5),
        "Japan": (3.5,2.0,5,2,2,0,32,5),"Turkey": (3.5,3.0,5,3,2,0,25,5),
        "USA": (3.5,3.5,5,6,2,0,13,4),"Mexico": (4.0,2.0,4,2,2,0,9,5),
        "South Korea": (4.5,2.0,4,1,2,0,40,5),"Italy": (3.5,2.0,4,3,3,0,6,8)},
        [("Germany","Paraguay"),("England","Denmark"),("Sweden","Senegal"),
         ("Spain","Ireland"),("Brazil","Belgium"),("Japan","Turkey"),
         ("USA","Mexico"),("South Korea","Italy")]),
    "2006": ("Italy", {
        "Germany": (5.5,2.0,8,2,3,0,9,7),"Sweden": (2.5,2.5,3,2,2,0,16,5),
        "Argentina": (6.0,1.5,8,1,4,0,4,7),"Mexico": (3.0,3.0,4,3,2,0,7,5),
        "England": (3.0,1.5,5,2,2,0,10,7),"Ecuador": (3.0,2.5,5,3,2,0,39,4),
        "Portugal": (4.0,1.5,5,1,3,0,8,6),"Netherlands": (3.0,1.5,3,1,2,0,3,6),
        "Italy": (4.5,1.0,5,1,3,0,13,10),"Australia": (3.0,3.0,5,5,2,0,42,5),
        "Switzerland": (3.5,0.5,4,0,2,0,35,7),"Ukraine": (3.0,3.5,5,4,2,0,45,5),
        "Brazil": (4.5,1.0,5,1,3,0,1,7),"Ghana": (3.5,3.0,4,3,2,0,48,4),
        "Spain": (5.0,1.0,8,1,3,0,5,7),"France": (2.5,1.0,3,1,2,0,8,8)},
        [("Germany","Sweden"),("Argentina","Mexico"),("England","Ecuador"),
         ("Portugal","Netherlands"),("Italy","Australia"),("Switzerland","Ukraine"),
         ("Brazil","Ghana"),("Spain","France")]),
    "2010": ("Spain", {
        "Uruguay": (4.0,1.5,4,0,2,150,16,6),"South Korea": (3.0,4.0,5,5,2,80,47,4),
        "USA": (3.5,3.0,4,3,2,100,14,5),"Ghana": (3.0,2.5,2,2,2,60,32,5),
        "Germany": (6.0,2.0,5,1,3,300,6,7),"England": (3.5,2.5,2,1,2,250,8,6),
        "Argentina": (6.0,2.5,7,1,4,330,7,5),"Mexico": (3.5,3.0,3,2,2,120,17,5),
        "Netherlands": (5.0,1.5,5,1,3,200,4,6),"Slovakia": (2.5,3.5,4,5,1,30,34,4),
        "Brazil": (5.0,1.5,5,2,3,280,1,7),"Chile": (3.5,2.5,3,2,2,150,18,5),
        "Paraguay": (3.0,1.5,3,1,2,80,31,6),"Japan": (3.5,2.0,4,2,2,90,45,5),
        "Spain": (5.5,1.5,4,2,3,330,2,9),"Portugal": (5.0,1.0,7,0,3,250,3,8)},
        [("Uruguay","South Korea"),("USA","Ghana"),("Germany","England"),
         ("Argentina","Mexico"),("Netherlands","Slovakia"),("Brazil","Chile"),
         ("Paraguay","Japan"),("Spain","Portugal")]),
    "2014": ("Germany", {
        "Brazil": (4.0,3.0,7,2,3,460,2,6),"Chile": (4.2,2.6,5,3,2,160,13,5),
        "Colombia": (5.5,2.0,9,2,6,220,5,6),"Uruguay": (3.5,3.5,4,4,2,230,6,5),
        "France": (5.8,1.8,8,2,3,450,17,7),"Nigeria": (2.5,3.0,3,3,1,120,28,5),
        "Germany": (6.0,2.5,7,2,4,560,1,8),"Algeria": (4.0,4.5,7,5,2,90,23,4),
        "Netherlands": (6.2,2.8,10,3,4,280,14,6),"Mexico": (3.5,1.5,4,1,2,120,19,7),
        "Costa Rica": (3.0,2.0,4,1,2,35,25,7),"Greece": (2.2,3.0,2,4,1,85,11,6),
        "Argentina": (4.5,2.5,6,3,4,480,4,6),"Switzerland": (4.0,5.0,7,6,2,180,7,6),
        "Belgium": (4.0,2.0,4,1,2,380,10,7),"USA": (3.0,3.5,4,4,2,105,12,6)},
        [("Brazil","Chile"),("Colombia","Uruguay"),("France","Nigeria"),
         ("Germany","Algeria"),("Netherlands","Mexico"),("Costa Rica","Greece"),
         ("Argentina","Switzerland"),("Belgium","USA")]),
    "2018": ("France", {
        "Uruguay": (4.0,1.5,5,0,3,335,14,7),"Portugal": (4.5,3.8,5,4,4,360,4,6),
        "France": (4.5,2.0,3,1,2,1080,7,8),"Argentina": (4.0,4.5,3,5,2,770,5,5),
        "Brazil": (5.5,1.8,5,1,2,965,2,8),"Mexico": (3.8,3.5,3,4,2,190,15,6),
        "Belgium": (7.0,2.5,9,2,4,740,3,7),"Japan": (3.5,4.0,4,4,2,135,28,5),
        "Spain": (5.5,4.5,6,5,3,1040,10,7),"Russia": (5.5,3.5,8,4,3,180,35,5),
        "Croatia": (6.0,2.0,7,1,3,385,19,6),"Denmark": (2.8,2.0,2,1,2,280,12,7),
        "Sweden": (4.0,2.0,5,2,2,190,20,6),"Switzerland": (4.0,4.0,5,4,2,280,6,6),
        "Colombia": (4.5,2.5,5,2,3,245,16,6),"England": (6.5,3.0,8,3,4,995,13,6)},
        [("Uruguay","Portugal"),("France","Argentina"),("Brazil","Mexico"),
         ("Belgium","Japan"),("Spain","Russia"),("Croatia","Denmark"),
         ("Sweden","Switzerland"),("Colombia","England")]),
    "2022": ("Argentina", {
        "Netherlands": (4.0,2.5,5,1,2,605,8,7),"USA": (3.5,2.0,2,1,2,255,15,6),
        "Argentina": (5.0,2.5,5,2,4,870,3,8),"Australia": (2.5,4.0,3,4,1,120,27,5),
        "Japan": (3.0,3.5,4,3,2,255,24,5),"Croatia": (4.0,2.0,4,1,2,290,12,7),
        "Brazil": (5.5,1.5,3,1,3,1140,1,7),"Korea Republic": (3.0,4.0,4,4,2,160,28,5),
        "England": (7.0,3.0,9,2,4,1260,5,6),"Senegal": (3.5,3.5,5,4,2,290,18,6),
        "France": (5.0,3.5,6,3,5,1090,4,6),"Poland": (2.5,3.0,2,2,2,280,26,6),
        "Morocco": (3.0,1.5,4,1,2,240,22,8),"Spain": (7.5,3.0,9,3,3,900,7,6),
        "Portugal": (5.5,3.5,6,4,3,940,9,6),"Switzerland": (3.5,3.5,4,3,2,285,16,6)},
        [("Netherlands","USA"),("Argentina","Australia"),("Japan","Croatia"),
         ("Brazil","Korea Republic"),("England","Senegal"),("France","Poland"),
         ("Morocco","Spain"),("Portugal","Switzerland")]),
}

# Pre-1994: no FIFA ranking / market value. Index 6 = pedigree (1-10); index 5 = 0.
TOURNAMENTS_LEGACY = {
    "1986": ("Argentina", {
        "Mexico": (3.5,2.0,4,2,2,0,6,6),"Bulgaria": (2.0,3.0,2,4,1,0,4,5),
        "Belgium": (3.5,3.0,5,5,2,0,6,6),"USSR": (4.5,2.5,9,1,3,0,7,7),
        "Brazil": (4.5,1.5,5,1,3,0,8,7),"Poland": (2.5,3.0,1,3,1,0,5,5),
        "Argentina": (4.5,1.5,6,2,6,0,8,7),"Uruguay": (2.5,3.5,2,7,2,0,6,6),
        "France": (4.0,1.5,5,1,4,0,8,7),"Italy": (3.0,2.5,5,6,2,0,7,7),
        "West Germany": (3.5,2.0,3,1,3,0,8,8),"Morocco": (2.5,2.0,3,1,2,0,5,6),
        "England": (3.5,1.5,3,1,4,0,7,6),"Paraguay": (3.0,3.0,4,3,2,0,5,5),
        "Spain": (4.0,2.0,5,2,3,0,7,7),"Denmark": (5.0,2.5,9,1,3,0,7,6)},
        [("Mexico","Bulgaria"),("Belgium","USSR"),("Brazil","Poland"),
         ("Argentina","Uruguay"),("France","Italy"),("West Germany","Morocco"),
         ("England","Paraguay"),("Spain","Denmark")]),
    "1990": ("West Germany", {
        "Cameroon": (3.0,3.5,5,5,3,0,5,5),"Colombia": (3.0,2.5,3,2,2,0,6,6),
        "Czechoslovakia": (3.5,2.0,6,3,2,0,6,6),"Costa Rica": (2.5,3.0,3,4,1,0,4,5),
        "Brazil": (4.5,1.5,4,1,3,0,8,7),"Argentina": (3.0,2.5,3,2,5,0,7,7),
        "West Germany": (5.0,1.5,10,3,4,0,9,8),"Netherlands": (3.5,2.0,3,2,3,0,7,7),
        "Republic of Ireland": (2.5,2.5,2,3,1,0,5,6),"Romania": (3.0,2.5,4,3,2,0,6,6),
        "Italy": (4.0,0.5,4,0,3,0,8,9),"Uruguay": (2.5,2.5,2,3,2,0,6,6),
        "Yugoslavia": (4.0,2.5,6,5,3,0,6,6),"Spain": (4.0,2.5,5,3,3,0,7,7),
        "England": (3.5,2.0,3,2,3,0,7,7),"Belgium": (3.5,2.0,6,3,2,0,6,6)},
        [("Cameroon","Colombia"),("Czechoslovakia","Costa Rica"),("Brazil","Argentina"),
         ("West Germany","Netherlands"),("Republic of Ireland","Romania"),
         ("Italy","Uruguay"),("Yugoslavia","Spain"),("England","Belgium")]),
    "1994": ("Brazil", {
        "Germany": (4.0,2.5,5,3,3,0,8,7),"Belgium": (3.0,2.5,4,3,2,0,6,6),
        "Spain": (4.5,2.5,6,4,3,0,7,7),"Switzerland": (3.5,3.0,5,4,2,0,5,6),
        "Saudi Arabia": (3.0,3.5,4,3,2,0,4,5),"Sweden": (4.5,2.5,6,3,3,0,7,6),
        "Romania": (4.0,3.0,5,5,3,0,6,6),"Argentina": (4.5,2.0,6,3,3,0,7,6),
        "Netherlands": (4.0,2.0,4,3,3,0,7,7),"Republic of Ireland": (2.5,2.5,2,2,1,0,5,6),
        "Brazil": (5.0,1.5,6,1,4,0,9,7),"USA": (2.5,3.0,3,3,2,0,4,6),
        "Nigeria": (4.0,2.5,6,2,3,0,6,6),"Italy": (3.5,2.0,4,3,4,0,8,7),
        "Mexico": (3.5,2.5,3,3,2,0,5,6),"Bulgaria": (3.5,3.0,6,3,3,0,5,6)},
        [("Germany","Belgium"),("Spain","Switzerland"),("Saudi Arabia","Sweden"),
         ("Romania","Argentina"),("Netherlands","Republic of Ireland"),("Brazil","USA"),
         ("Nigeria","Italy"),("Mexico","Bulgaria")]),
    "1998": ("France", {
        "Italy": (4.0,1.5,7,3,3,0,8,8),"Norway": (3.0,2.5,5,4,2,0,5,6),
        "Brazil": (4.5,2.5,6,3,4,0,9,7),"Chile": (3.0,3.0,4,4,2,0,5,5),
        "France": (4.5,1.0,8,1,3,0,8,8),"Paraguay": (2.5,1.5,3,1,2,0,5,8),
        "Nigeria": (3.5,3.0,5,5,3,0,6,6),"Denmark": (3.5,2.5,5,3,2,0,6,6),
        "Germany": (4.0,2.0,6,3,3,0,8,7),"Mexico": (3.5,2.5,7,5,2,0,5,6),
        "Netherlands": (4.5,2.0,7,2,3,0,8,7),"Yugoslavia": (4.0,2.5,4,4,3,0,6,6),
        "Romania": (3.5,2.0,4,2,2,0,6,6),"Croatia": (4.0,2.0,4,2,3,0,7,6),
        "Argentina": (4.5,2.0,7,3,3,0,7,7),"England": (4.0,2.5,5,2,3,0,7,7)},
        [("Italy","Norway"),("Brazil","Chile"),("France","Paraguay"),
         ("Nigeria","Denmark"),("Germany","Mexico"),("Netherlands","Yugoslavia"),
         ("Romania","Croatia"),("Argentina","England")]),
}


def champion_rank(results, winner):
    for i, (team, _) in enumerate(results, 1):
        if team == winner:
            return i, dict(results)[team]
    return None, 0.0


def run_set(name, tours, has_priors, n_sims):
    print(f"\n{'='*56}\n{name}\n{'='*56}")
    ranks = []
    for year, (winner, teams, bracket) in tours.items():
        res = simulate(teams, bracket, WEIGHTS, n_sims=n_sims,
                       has_priors=has_priors, seed=7)
        rank, prob = champion_rank(res, winner)
        ranks.append(rank)
        flag = "TOP-2" if rank <= 2 else ("TOP-3" if rank <= 3 else f"#{rank}")
        print(f"  {year}: {winner:<14} champion predicted #{rank} "
              f"({100*prob:.1f}%)  [{flag}]")
    top2 = sum(1 for r in ranks if r <= 2)
    print(f"  -> champion top-2 in {top2}/{len(ranks)} tournaments")
    return ranks


def main():
    n_sims = 150000
    r_modern = run_set("IN-SAMPLE TUNING SET (2002-2022)",
                       TOURNAMENTS_MODERN, has_priors=True, n_sims=n_sims)
    r_legacy = run_set("OUT-OF-SAMPLE HELD-OUT SET (1986-1998)",
                       TOURNAMENTS_LEGACY, has_priors=False, n_sims=n_sims)
    allr = r_modern + r_legacy
    print(f"\n{'='*56}")
    print(f"OVERALL (1986-2022): champion top-2 in "
          f"{sum(1 for r in allr if r<=2)}/{len(allr)} tournaments")
    print(f"{'='*56}")


if __name__ == "__main__":
    main()
