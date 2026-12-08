# Extracted from SemBench-CADENZA; see benchmarks/sembench/SOURCE.md.
import pandas as pd
from pathlib import Path
import os
from lotus.dtype_extensions import ImageArray

from ..context import QueryContext
from .mmqa_seeds import load_join_seeds

class CadenzaRunner(QueryContext):

    def _configure_lotus_for_join_type(self, join_type: str):
        """No-op stub for cadenza/coarse path.

        The mmqa LotusRunner uses this to swap rm/vs in lotus.settings for
        text vs image vs mixed joins. Cadenza orchestrates resources via
        ResourceManager (not lotus.settings.rm), so this hook is irrelevant
        for the Cadenza/Coarse pipeline backends — keep it as a no-op so
        per-query code shared with the LotusRunner doesn't crash.
        """
        return None

    def _execute_q1(self) -> pd.DataFrame:
        """Q1: Find the director of the movie that has Ben Piazza as Bob Whitewood."""
        table_df = self.load_data("ben_piazza.csv", sep=",", quotechar='"')
        text_df = self.load_data("ben_piazza_text_data.csv", sep=",", quotechar='"')

        text_input_cols = ["text"]
        text_output_cols = {"director": "The director of the movie"}
        processed_text_df = text_df.sem_extract(
            text_input_cols,
            text_output_cols,
            extract_quotes=False,
            return_raw_outputs=False,
        )

        joined_df = pd.merge(
            table_df, processed_text_df,
            left_on="Title", right_on="title", how="left",
        )
        result_df = joined_df[joined_df["Role"] == "Bob Whitewood"]["director"]
        return result_df

    def _execute_q2a(self) -> pd.DataFrame:
        table_df = self.load_data("ap_warrior.csv", sep=",", quotechar='"')
        image_dir = os.path.join(self.data_path, "images")
        image_filenames = os.listdir(image_dir)
        image_filepaths = []
        for image_id in image_filenames:
            if image_id.endswith(".png") or image_id.endswith(".jpg"):
                image_filepaths.append(os.path.join(image_dir, image_id))

        image_df = pd.DataFrame(
            {
                "image": ImageArray(image_filepaths),
                "image_filepath": image_filepaths,
            }
        )

        # Reset indices for approximate policy
        if hasattr(self, "policy") and self.policy == "approximate":
            image_df = image_df.reset_index(drop=True)
            table_df = table_df.reset_index(drop=True)

        prompt = "{image} shows the logo of horse racetrack {Track}"

        seed_pairs = load_join_seeds(
            "2a",
            left_df=image_df,
            right_df=table_df,
            left_id_col="image_filepath",
            right_id_col="ID",
            left_holds_table=False,
        )

        # Logo joins have <0.2% positive density and the LLM oracle
        # hallucinates positives on near-miss racetrack pairs (1/6 FP
        # observed on Q2a). Shrink the validation sample to exactly the
        # seed count so BO trains only on user-supplied gold-anchored
        # labels, eliminating oracle contamination.
        self.cadenza_config.common.sample_size = len(seed_pairs[0])

        result_df = image_df.sem_join(
            table_df,
            join_instruction=prompt,
            seed_examples=seed_pairs,
        )

        result_df["image_id"] = result_df["image_filepath"].apply(
            lambda x: x.split("/")[-1]
        )

        return result_df[["ID", "image_id"]]

    def _execute_q2b(self) -> pd.DataFrame:
        """
        Execute q2b.

        Returns:
            DataFrame with columns: ID, image_id, color
        """
        # Configure for image-only join
        self._configure_lotus_for_join_type("image")

        table_df = self.load_data("ap_warrior.csv", sep=",", quotechar='"')
        image_dir = os.path.join(self.data_path, "images")
        image_filenames = os.listdir(image_dir)
        image_filepaths = []
        for image_id in image_filenames:
            if image_id.endswith(".png") or image_id.endswith(".jpg"):
                image_filepaths.append(os.path.join(image_dir, image_id))

        image_df = pd.DataFrame(
            {
                "image": ImageArray(image_filepaths),
                "image_filepath": image_filepaths,
            }
        )

        # Reset indices for approximate policy
        if hasattr(self, "policy") and self.policy == "approximate":
            image_df = image_df.reset_index(drop=True)
            table_df = table_df.reset_index(drop=True)

        prompt = "{image} shows the logo of horse racetrack {Track}"

        seed_pairs = load_join_seeds(
            "2b",
            left_df=image_df,
            right_df=table_df,
            left_id_col="image_filepath",
            right_id_col="ID",
            left_holds_table=False,
        )

        self.cadenza_config.common.sample_size = len(seed_pairs[0])

        result_df = image_df.sem_join(
            table_df,
            join_instruction=prompt,
            seed_examples=seed_pairs,
        )

        result_df["image_id"] = result_df["image_filepath"].apply(
            lambda x: x.split("/")[-1]
        )

        # Restore default sample size for the post-join sem_extract; the
        # seeds-only override above is specific to the join's BO target.
        self.cadenza_config.common.sample_size = 50

        input_cols = ["image"]
        output_cols = {
            "color": (
                "The dominant color of the logo. Respond with a single "
                "common color word (e.g., blue, red, green, yellow, "
                "orange, purple, black, white, brown, pink, gray). Do "
                "not respond with 'unknown' or 'not available' — give "
                "your best guess from the image."
            ),
        }
        result_df = result_df.sem_extract(
            input_cols,
            output_cols,
            extract_quotes=False,
            return_raw_outputs=False,
        )

        return result_df[["ID", "image_id", "color"]]

    def _execute_q3a(self) -> pd.DataFrame:
        """Q3a: Which movies are comedies?"""
        text_df = self.load_data("lizzy_caplan_text_data.csv", sep=",", quotechar='"')
        prompt = "{title} is a comedy movie given their description: {text}"
        result_df = text_df.sem_filter(prompt)
        return result_df[["title"]]

    def _execute_q3f(self) -> pd.DataFrame:
        """Q3f: Which movies are romantic comedies?"""
        text_df = self.load_data("lizzy_caplan_text_data.csv", sep=",", quotechar='"')
        prompt = "{title} is a romantic comedy given their description: {text}"
        result_df = text_df.sem_filter(prompt)
        return result_df[["title"]]

    def _execute_q4(self) -> pd.DataFrame:
        """Q4: Categorize movies by genre.

        Ported from PZ runner: extract comma-separated genres per movie,
        explode into (genre, title) pairs, group by genre.
        """
        text_df = self.load_data("lizzy_caplan_text_data.csv", sep=",", quotechar='"')
        target_values = [
            "Orange County", "Mean Girls", "Love Is the Drug", "Crashing",
            "Cloverfield", "My Best Friend's Girl", "Crossing Over",
            "Hot Tub Time Machine", "The Last Rites of Ransom Pride", "127 Hours",
            "High Road", "Save the Date", "Bachelorette",
            "3, 2, 1... Frankie Go Boom", "Queens of Country", "Item 47",
            "The Interview", "The Night Before", "Now You See Me 2", "Allied",
            "The Disaster Artist", "Extinction",
            "The People We Hate at the Wedding", "Cobweb",
        ]
        text_df = text_df[text_df["title"].isin(target_values)]
        result_df = text_df.sem_extract(
            ["text"],
            {"genres": "The genres of the movie, separated by commas"},
            extract_quotes=False,
            return_raw_outputs=False,
        )

        expanded = []
        for _, row in result_df.iterrows():
            title = row["title"]
            g = row.get("genres", "")
            if isinstance(g, str):
                for genre in g.split(","):
                    genre = genre.lower().strip()
                    if genre:
                        expanded.append({"genre": genre, "title": title})

        if not expanded:
            return pd.DataFrame(columns=["genre", "movies_in_genre"])
        df_exp = pd.DataFrame(expanded)
        out = (
            df_exp.groupby("genre")["title"]
                  .apply(lambda x: ", ".join(x))
                  .reset_index()
                  .rename(columns={"title": "movies_in_genre"})
        )
        return out

    def _execute_q5(self) -> pd.DataFrame:
        """Q5: Find the actor in all listed movies."""
        text_df = self.load_data("lizzy_caplan_text_data.csv", sep=",", quotechar='"')
        target_values = [
            "Love Is the Drug", "Crashing", "Cloverfield", "My Best Friend's Girl",
            "Hot Tub Time Machine", "The Last Rites of Ransom Pride", "Save the Date",
            "Bachelorette", "3, 2, 1... Frankie Go Boom", "Queens of Country",
            "Item 47", "The Night Before", "Now You See Me 2", "Allied",
            "Extinction", "Cobweb",
        ]
        text_df = text_df[text_df["title"].isin(target_values)]
        prompt = (
            "Who has played a role in all the movies {title} listed in "
            "the table given their descriptions {text}? Return ONLY the "
            "actor's full name. No prefix like 'Answer:', no quotes, no "
            "period, no explanation — just the name."
        )
        result_df = text_df.sem_agg(prompt)

        def _clean(s: str) -> str:
            s = str(s).strip()
            for prefix in ("answer:", "Answer:", "ANSWER:"):
                if s.lower().startswith(prefix.lower()):
                    s = s[len(prefix):].strip()
            return s.strip('.\'"').strip()

        result_df = result_df.copy()
        result_df["_output"] = result_df["_output"].apply(_clean)
        return result_df[["_output"]]

    def _execute_q6a(self) -> pd.DataFrame:
        """Q6a: Airlines flying to Frankfurt."""
        table_df = self.load_data("tampa_international_airport.csv", sep=",", quotechar='"')
        prompt = "Given destinations '{Destinations}' of {Airlines}, the airline has flights to Frankfurt"
        result_df = table_df.sem_filter(prompt)
        return result_df[["Airlines"]]

    def _execute_q6b(self) -> pd.DataFrame:
        """Q6b: Airlines flying to Germany."""
        table_df = self.load_data("tampa_international_airport.csv", sep=",", quotechar='"')
        prompt = "Given destinations '{Destinations}' of {Airlines}, the airline has flights to Germany"
        result_df = table_df.sem_filter(prompt)
        return result_df[["Airlines"]]

    def _execute_q6c(self) -> pd.DataFrame:
        """Q6c: Airlines flying to Europe."""
        table_df = self.load_data("tampa_international_airport.csv", sep=",", quotechar='"')
        prompt = "Given destinations '{Destinations}' of {Airlines}, the airline has flights to Europe"
        result_df = table_df.sem_filter(prompt)
        return result_df[["Airlines"]]

    def _execute_q7(self) -> pd.DataFrame:
        """Q7: Match airline logos in images to airlines."""
        self._configure_lotus_for_join_type("image")
        table_df = self.load_data("tampa_international_airport.csv", sep=",", quotechar='"')
        image_dir = os.path.join(self.data_path, "images")
        image_filepaths = [
            os.path.join(image_dir, f)
            for f in os.listdir(image_dir)
            if f.endswith((".png", ".jpg"))
        ]
        image_df = pd.DataFrame({
            "image": ImageArray(image_filepaths),
            "image_filepath": image_filepaths,
        })

        prompt = "{image} shows the logo of {Airlines}"
        seed_pairs = load_join_seeds(
            "7",
            left_df=table_df,
            right_df=image_df,
            left_id_col="Airlines",
            right_id_col="image_filepath",
            left_holds_table=True,
            hard_negatives=True,
        )
        self.cadenza_config.common.sample_size = len(seed_pairs[0])
        result_df = table_df.sem_join(
            image_df, prompt, strategy="zs-cot",
            seed_examples=seed_pairs,
        )
        result_df["image_id"] = result_df["image_filepath"].apply(
            lambda x: x.split("/")[-1]
        )
        return result_df[["Airlines", "image_id"]]
