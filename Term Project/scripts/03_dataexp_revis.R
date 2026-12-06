# IDS 570 term project: data exploration revision
# This script reads the original 20-thread file and writes new derived outputs.
# It never overwrites the source data or the data-exploration outputs.

suppressPackageStartupMessages({
  library(tidyverse)
  library(tidytext)
  library(quanteda)
})

source_file <- paste0(
  "/Users/linyuxin/Desktop/IDS/data exploration/data/processed/",
  "selected_utterances.csv.gz"
)
project_dir <- "/Users/linyuxin/Desktop/IDS/term project"
output_dir <- file.path(project_dir, "outputs", "dataexp_revis")
figure_dir <- file.path(output_dir, "figures")
dir.create(output_dir, recursive = TRUE, showWarnings = FALSE)
dir.create(figure_dir, recursive = TRUE, showWarnings = FALSE)

utterances <- read_csv(source_file, show_col_types = FALSE) %>%
  mutate(
    text = replace_na(text, ""),
    title = replace_na(title, ""),
    is_removed = replace_na(is_removed, FALSE),
    text_lower = str_to_lower(str_squish(text))
  )

# -----------------------------------------------------------------------------
# Steps 1-2: correct the sampling terminology and document missingness.
# -----------------------------------------------------------------------------

sample_audit <- utterances %>%
  summarise(
    threads = n_distinct(thread_id),
    original_posts = sum(utterance_type == "original_post"),
    comment_records = sum(utterance_type != "original_post"),
    available_comments = sum(
      utterance_type != "original_post" & !is_removed
    ),
    removed_or_deleted_comments = sum(
      utterance_type != "original_post" & is_removed
    ),
    removed_or_deleted_percent =
      100 * removed_or_deleted_comments / comment_records
  )

missingness_by_thread <- utterances %>%
  filter(utterance_type != "original_post") %>%
  group_by(thread_id, sample_group, title) %>%
  summarise(
    comment_records = n(),
    available_comments = sum(!is_removed),
    removed_or_deleted = sum(is_removed),
    removed_or_deleted_percent = 100 * removed_or_deleted / comment_records,
    .groups = "drop"
  ) %>%
  arrange(desc(removed_or_deleted_percent))

write_csv(sample_audit, file.path(output_dir, "sample_audit.csv"))
write_csv(
  missingness_by_thread,
  file.path(output_dir, "missingness_by_thread.csv")
)

# -----------------------------------------------------------------------------
# Step 7: audit confirmed automated/bot records.
# -----------------------------------------------------------------------------

utterances_audited <- utterances %>%
  mutate(
    automated_category = case_when(
      str_detect(text_lower, fixed("did someone say teddy?")) &
        str_detect(text_lower, fixed("xveg35z.jpg")) ~ "teddy_repeat",
      str_starts(text_lower, "vaccines do not cause autism") &
        str_detect(text_lower, fixed("automatically generated")) ~
        "vaccine_auto_reply",
      str_starts(text_lower, "i flipped a coin for you") &
        str_detect(text_lower, fixed("coinflipbot")) ~ "coinflipbot",
      str_detect(
        text_lower,
        fixed("i am a bot, and this action was performed automatically")
      ) ~ "automoderator",
      str_detect(text_lower, fixed("beep boop. i'm a bot")) ~ "youtube_bot",
      str_starts(text_lower, "#####&amp;#009;") &
        str_detect(text_lower, fixed("wikipedia.org/wiki/")) ~
        "wiki_auto_reply",
      TRUE ~ NA_character_
    )
  )

automated_audit <- utterances_audited %>%
  filter(!is.na(automated_category)) %>%
  select(
    automated_category, thread_id, sample_group, title,
    utterance_id, reply_to, speaker_id, utterance_type, text
  ) %>%
  arrange(automated_category, thread_id, utterance_id)

automated_summary <- automated_audit %>%
  count(automated_category, utterance_type, name = "records") %>%
  arrange(desc(records))

stopifnot(nrow(automated_audit) == 840)
stopifnot(all(automated_audit$utterance_type == "nested_reply"))

write_csv(
  automated_audit,
  file.path(output_dir, "confirmed_automated_utterances.csv")
)
write_csv(
  automated_summary,
  file.path(output_dir, "confirmed_automated_summary.csv")
)

clean_utterances <- utterances_audited %>%
  filter(is.na(automated_category)) %>%
  select(-text_lower, -automated_category)

write_csv(
  clean_utterances,
  file.path(output_dir, "selected_utterances_without_automated.csv.gz")
)

bot_impact_audit <- tibble(
  stage = c("archived records", "available text", "available human text"),
  comments = c(
    sum(utterances$utterance_type != "original_post"),
    sum(utterances$utterance_type != "original_post" & !utterances$is_removed),
    sum(
      clean_utterances$utterance_type != "original_post" &
        !clean_utterances$is_removed
    )
  )
)
write_csv(bot_impact_audit, file.path(output_dir, "bot_impact_audit.csv"))

p_bot <- automated_summary %>%
  ggplot(aes(x = records, y = reorder(automated_category, records))) +
  geom_col(fill = "#3B6E8F") +
  labs(
    title = "Confirmed automated records removed from the 20-thread corpus",
    x = "Records",
    y = NULL
  ) +
  theme_minimal(base_size = 11)

ggsave(
  file.path(figure_dir, "confirmed_automated_records.png"),
  p_bot,
  width = 7.5,
  height = 4.5,
  dpi = 200,
  bg = "white"
)

# -----------------------------------------------------------------------------
# Tokenization and the two previously approved cleaning variants.
# -----------------------------------------------------------------------------

data("stop_words", package = "tidytext")

confirmed_noise <- c(
  "http", "https", "www", "com", "org", "html", "shtml", "jhtml",
  "index.php", "amp", "lt", "gt", "nbsp", "utf8", "x200b", "imgur",
  "jpg", "jpeg", "png", "gif", "gifs", "xveg35z", "i.imgur.com",
  "imgur.com", "xveg35z.jpg", "wiki", "wikipedia", "wikimedia",
  "wikiquote", "autowikibot", "ask_wikibot", "en.wikipedia.org",
  "en.m.wikipedia.org", "en.wiktionary.org", "www.youtube.com", "youtu.be",
  "www.reddit.com", "www.np.reddit.com", "np.reddit.com", "reddit.com",
  "xkcd.com", "www.xkcd.com", "www.explainxkcd.com", "xkcdref.info",
  "coinflipbot.re", "i’m", "it’s", "don’t", "you’re", "that’s",
  "didn’t", "she’s", "i’ve", "he’s", "they’re", "can’t", "would've",
  "doesn’t", "there’s", "wasn’t", "y'all", "i’d", "we’re", "wouldn’t",
  "isn’t", "that'd", "that'll", "aren’t", "could've", "couldn’t", "i’ll",
  "who'd", "who’s", "won’t", "must've", "there'll", "we’ll", "we’ve",
  "who've", "you’ve", "how'd", "shouldn’t", "there'd", "they’ve",
  "what’s", "where'd", "y'know", "haven’t", "he’ll", "it’ll", "might've",
  "must’ve", "she’ll", "should've", "should’ve", "this'll", "weren’t",
  "what'll", "who're", "would’ve", "you’ll", "arn't", "coulden't",
  "did't", "does't", "dosen't", "dosn't", "iwasn't", "wan't", "who'r",
  "you'r", "i'm19", "y'all're", "y'all'ren't", "you'dn't've", "else's",
  "everyone's", "someone's", "anyone's", "one's", "nobody's", "mine's",
  "other's", "something's", "nothing's", "whoever's", "everything's",
  "so's"
)

possible_low_information <- c(
  "people", "lot", "makes", "pretty", "stuff", "real",
  "child", "children", "kid", "kids"
)

tokenize_corpus <- function(data, corpus_stage) {
  available <- data %>%
    filter(!is_removed) %>%
    mutate(
      base_scope = if_else(
        utterance_type == "original_post",
        "original_post",
        "all_comments"
      ),
      analysis_text = if_else(
        utterance_type == "original_post",
        str_c(title, text, sep = "\n"),
        text
      )
    )

  all_tokens <- available %>%
    select(
      thread_id, sample_group, title, utterance_id,
      utterance_type, base_scope, datetime, analysis_text
    ) %>%
    unnest_tokens(word, analysis_text) %>%
    group_by(thread_id, utterance_id) %>%
    mutate(token_position = row_number()) %>%
    ungroup() %>%
    filter(str_detect(word, "[a-z]")) %>%
    mutate(corpus_stage = corpus_stage)

  standard <- all_tokens %>%
    anti_join(stop_words %>% distinct(word), by = "word")

  definite <- standard %>%
    filter(!word %in% confirmed_noise) %>%
    mutate(dataset_version = "standard_plus_definite")

  definite_possible <- definite %>%
    filter(!word %in% possible_low_information) %>%
    mutate(dataset_version = "standard_plus_definite_plus_possible")

  list(
    all = all_tokens,
    variants = bind_rows(definite, definite_possible),
    definite = definite,
    definite_possible = definite_possible
  )
}

tokens_raw <- tokenize_corpus(utterances, "before_automated_removal")
tokens_clean <- tokenize_corpus(clean_utterances, "after_automated_removal")

cleaning_counts <- bind_rows(
  tokens_raw$variants %>% count(corpus_stage, dataset_version),
  tokens_clean$variants %>% count(corpus_stage, dataset_version)
) %>%
  distinct()
write_csv(cleaning_counts, file.path(output_dir, "retained_token_counts.csv"))

# -----------------------------------------------------------------------------
# Steps 3 and 8: rerun TF-IDF and correct its robustness interpretation.
# -----------------------------------------------------------------------------

calculate_thread_tfidf <- function(token_data) {
  metadata <- token_data %>%
    distinct(corpus_stage, dataset_version, thread_id, sample_group, title)

  token_data %>%
    group_by(corpus_stage, dataset_version) %>%
    group_modify(function(.x, .y) {
      tfidf_matrix <- .x %>%
        count(thread_id, word, name = "n") %>%
        cast_dfm(document = thread_id, term = word, value = n) %>%
        dfm_tfidf() %>%
        as.matrix()

      map_dfr(rownames(tfidf_matrix), function(document_name) {
        scores <- tfidf_matrix[document_name, ]
        highest <- scores[scores > 0] %>%
          sort(decreasing = TRUE) %>%
          head(10)
        tibble(
          thread_id = document_name,
          rank = seq_along(highest),
          word = names(highest),
          tfidf = unname(highest)
        )
      })
    }) %>%
    ungroup() %>%
    left_join(
      metadata,
      by = c("corpus_stage", "dataset_version", "thread_id")
    ) %>%
    arrange(corpus_stage, dataset_version, thread_id, rank)
}

all_tfidf <- calculate_thread_tfidf(
  bind_rows(tokens_raw$variants, tokens_clean$variants)
)
write_csv(all_tfidf, file.path(output_dir, "tfidf_top10_all_conditions.csv"))

tfidf_variant_check <- all_tfidf %>%
  filter(corpus_stage == "after_automated_removal") %>%
  group_by(thread_id, dataset_version) %>%
  summarise(term_set = list(sort(word)), .groups = "drop") %>%
  pivot_wider(names_from = dataset_version, values_from = term_set) %>%
  rowwise() %>%
  mutate(
    identical_top10 = identical(
      standard_plus_definite,
      standard_plus_definite_plus_possible
    )
  ) %>%
  ungroup() %>%
  select(thread_id, identical_top10)

write_csv(
  tfidf_variant_check,
  file.path(output_dir, "tfidf_cleaning_variant_check.csv")
)

tfidf_bot_impact <- all_tfidf %>%
  filter(dataset_version == "standard_plus_definite") %>%
  group_by(thread_id, corpus_stage) %>%
  summarise(term_set = list(sort(word)), .groups = "drop") %>%
  pivot_wider(names_from = corpus_stage, values_from = term_set) %>%
  rowwise() %>%
  mutate(
    shared_top10_terms = length(intersect(
      before_automated_removal,
      after_automated_removal
    )),
    identical_top10 = identical(
      before_automated_removal,
      after_automated_removal
    )
  ) %>%
  ungroup() %>%
  select(thread_id, shared_top10_terms, identical_top10)

write_csv(
  tfidf_bot_impact,
  file.path(output_dir, "tfidf_bot_removal_impact.csv")
)

tfidf_plot_data <- all_tfidf %>%
  filter(
    dataset_version == "standard_plus_definite",
    thread_id == "6hbeqa"
  ) %>%
  mutate(label = paste(corpus_stage, word, sep = "___"))

p_tfidf <- ggplot(
  tfidf_plot_data,
  aes(x = tfidf, y = reorder(label, tfidf))
) +
  geom_col(fill = "#3B6E8F") +
  facet_wrap(~ corpus_stage, scales = "free_y", ncol = 2) +
  scale_y_discrete(labels = function(x) str_remove(x, ".*___")) +
  labs(
    title = "Thread 6hbeqa TF-IDF terms before and after bot removal",
    x = "TF-IDF",
    y = NULL
  ) +
  theme_minimal(base_size = 11)

ggsave(
  file.path(figure_dir, "tfidf_thread_6hbeqa_before_after.png"),
  p_tfidf,
  width = 9,
  height = 5,
  dpi = 200,
  bg = "white"
)

# -----------------------------------------------------------------------------
# Steps 4-5 and 8: rerun sentiment and inspect driver words/denominators.
# -----------------------------------------------------------------------------

nrc_path <- paste0(
  "/Users/linyuxin/Desktop/IDS/data exploration/data/external/textdata/",
  "nrc/NRCWordEmotion.rds"
)
nrc_lexicon <- readRDS(nrc_path) %>%
  transmute(word = str_to_lower(word), sentiment, lexicon = "NRC") %>%
  distinct()

bing_lexicon <- get_sentiments("bing") %>%
  transmute(word = str_to_lower(word), sentiment, lexicon = "Bing") %>%
  distinct()

sentiment_lexicons <- bind_rows(nrc_lexicon, bing_lexicon)
nrc_emotions <- c(
  "anger", "anticipation", "disgust", "fear",
  "joy", "sadness", "surprise", "trust"
)

custom_stopword_lexicon_overlap <- tibble(
  word = possible_low_information
) %>%
  left_join(sentiment_lexicons, by = "word", relationship = "many-to-many") %>%
  filter(!is.na(sentiment)) %>%
  arrange(word, lexicon, sentiment)

write_csv(
  custom_stopword_lexicon_overlap,
  file.path(output_dir, "possible_stopwords_sentiment_overlap.csv")
)

sentiment_tokens <- bind_rows(
  tokens_clean$variants %>%
    mutate(
      text_scope = if_else(
        utterance_type == "original_post",
        "original_post",
        "all_comments"
      )
    ),
  tokens_clean$variants %>%
    mutate(text_scope = "whole_thread")
)

sentiment_documents <- sentiment_tokens %>%
  distinct(dataset_version, thread_id, sample_group, title, text_scope)

sentiment_token_totals <- sentiment_tokens %>%
  count(
    dataset_version, thread_id, sample_group, title, text_scope,
    name = "total_tokens"
  )

sentiment_word_counts <- sentiment_tokens %>%
  count(
    dataset_version, thread_id, sample_group, title, text_scope, word,
    name = "term_count"
  )

sentiment_levels <- sentiment_lexicons %>%
  distinct(lexicon, sentiment)

unweighted_observed <- sentiment_word_counts %>%
  inner_join(sentiment_lexicons, by = "word", relationship = "many-to-many") %>%
  group_by(
    dataset_version, thread_id, sample_group, title, text_scope,
    lexicon, sentiment
  ) %>%
  summarise(matched_tokens = sum(term_count), .groups = "drop")

unweighted_results <- sentiment_documents %>%
  crossing(sentiment_levels) %>%
  left_join(
    unweighted_observed,
    by = c(
      "dataset_version", "thread_id", "sample_group", "title",
      "text_scope", "lexicon", "sentiment"
    )
  ) %>%
  left_join(
    sentiment_token_totals,
    by = c(
      "dataset_version", "thread_id", "sample_group", "title", "text_scope"
    )
  ) %>%
  mutate(
    matched_tokens = replace_na(matched_tokens, 0L),
    rate_per_1000_tokens = 1000 * matched_tokens / total_tokens
  )

sentiment_tfidf_terms <- sentiment_word_counts %>%
  group_by(dataset_version, text_scope) %>%
  group_modify(
    ~ bind_tf_idf(.x, term = word, document = thread_id, n = term_count)
  ) %>%
  ungroup()

total_tfidf_by_document <- sentiment_tfidf_terms %>%
  group_by(dataset_version, thread_id, sample_group, title, text_scope) %>%
  summarise(total_tfidf = sum(tf_idf), .groups = "drop")

weighted_observed <- sentiment_tfidf_terms %>%
  inner_join(sentiment_lexicons, by = "word", relationship = "many-to-many") %>%
  group_by(
    dataset_version, thread_id, sample_group, title, text_scope,
    lexicon, sentiment
  ) %>%
  summarise(sentiment_tfidf = sum(tf_idf), .groups = "drop")

weighted_results <- sentiment_documents %>%
  crossing(sentiment_levels) %>%
  left_join(
    weighted_observed,
    by = c(
      "dataset_version", "thread_id", "sample_group", "title",
      "text_scope", "lexicon", "sentiment"
    )
  ) %>%
  left_join(
    total_tfidf_by_document,
    by = c(
      "dataset_version", "thread_id", "sample_group", "title", "text_scope"
    )
  ) %>%
  mutate(
    sentiment_tfidf = replace_na(sentiment_tfidf, 0),
    tfidf_share = if_else(
      total_tfidf > 0,
      sentiment_tfidf / total_tfidf,
      NA_real_
    )
  )

nrc_unweighted_summary <- unweighted_results %>%
  filter(lexicon == "NRC", sentiment %in% nrc_emotions) %>%
  group_by(dataset_version, text_scope, sentiment) %>%
  summarise(
    mean_thread_rate = mean(rate_per_1000_tokens),
    median_thread_rate = median(rate_per_1000_tokens),
    .groups = "drop"
  )

nrc_weighted_summary <- weighted_results %>%
  filter(lexicon == "NRC", sentiment %in% nrc_emotions) %>%
  group_by(dataset_version, text_scope, sentiment) %>%
  summarise(
    mean_thread_tfidf_share = mean(tfidf_share, na.rm = TRUE),
    median_thread_tfidf_share = median(tfidf_share, na.rm = TRUE),
    .groups = "drop"
  )

bing_unweighted_net <- unweighted_results %>%
  filter(lexicon == "Bing") %>%
  select(
    dataset_version, thread_id, sample_group, title,
    text_scope, sentiment, rate_per_1000_tokens
  ) %>%
  pivot_wider(
    names_from = sentiment,
    values_from = rate_per_1000_tokens,
    values_fill = 0
  ) %>%
  mutate(net_sentiment = positive - negative)

bing_unweighted_summary <- bing_unweighted_net %>%
  group_by(dataset_version, text_scope) %>%
  summarise(
    mean_positive_rate = mean(positive),
    mean_negative_rate = mean(negative),
    mean_net_sentiment = mean(net_sentiment),
    median_net_sentiment = median(net_sentiment),
    .groups = "drop"
  )

bing_weighted_net <- weighted_results %>%
  filter(lexicon == "Bing") %>%
  select(
    dataset_version, thread_id, sample_group, title,
    text_scope, sentiment, tfidf_share
  ) %>%
  pivot_wider(names_from = sentiment, values_from = tfidf_share, values_fill = 0) %>%
  mutate(tfidf_net_sentiment = positive - negative)

bing_weighted_summary <- bing_weighted_net %>%
  group_by(dataset_version, text_scope) %>%
  summarise(
    mean_positive_share = mean(positive, na.rm = TRUE),
    mean_negative_share = mean(negative, na.rm = TRUE),
    mean_net_share = mean(tfidf_net_sentiment, na.rm = TRUE),
    .groups = "drop"
  )

sentiment_drivers <- sentiment_word_counts %>%
  inner_join(sentiment_lexicons, by = "word", relationship = "many-to-many") %>%
  group_by(dataset_version, text_scope, lexicon, sentiment, word) %>%
  summarise(matched_tokens = sum(term_count), .groups = "drop") %>%
  group_by(dataset_version, text_scope, lexicon, sentiment) %>%
  mutate(
    category_matched_tokens = sum(matched_tokens),
    share_of_category = matched_tokens / category_matched_tokens
  ) %>%
  slice_max(matched_tokens, n = 15, with_ties = FALSE) %>%
  arrange(
    dataset_version, text_scope, lexicon, sentiment,
    desc(matched_tokens)
  ) %>%
  ungroup()

denominator_sensitivity <- unweighted_results %>%
  select(
    dataset_version, thread_id, text_scope, lexicon, sentiment,
    total_tokens, matched_tokens, rate_per_1000_tokens
  ) %>%
  pivot_wider(
    names_from = dataset_version,
    values_from = c(total_tokens, matched_tokens, rate_per_1000_tokens),
    names_sep = "___"
  ) %>%
  mutate(
    token_denominator_change =
      total_tokens___standard_plus_definite_plus_possible -
      total_tokens___standard_plus_definite,
    matched_numerator_change =
      matched_tokens___standard_plus_definite_plus_possible -
      matched_tokens___standard_plus_definite,
    rate_change =
      rate_per_1000_tokens___standard_plus_definite_plus_possible -
      rate_per_1000_tokens___standard_plus_definite
  )

# Recalculate compact before/after summaries to assess whether removing the
# confirmed automated records changes the substantive sentiment pattern.
summarize_sentiment_stage <- function(variant_tokens, corpus_stage_name) {
  stage_tokens <- bind_rows(
    variant_tokens %>%
      mutate(
        text_scope = if_else(
          utterance_type == "original_post",
          "original_post",
          "all_comments"
        )
      ),
    variant_tokens %>% mutate(text_scope = "whole_thread")
  )

  stage_documents <- stage_tokens %>%
    distinct(dataset_version, thread_id, text_scope)

  stage_totals <- stage_tokens %>%
    count(dataset_version, thread_id, text_scope, name = "total_tokens")

  stage_word_counts <- stage_tokens %>%
    count(
      dataset_version, thread_id, text_scope, word,
      name = "term_count"
    )

  stage_unweighted <- stage_word_counts %>%
    inner_join(
      sentiment_lexicons,
      by = "word",
      relationship = "many-to-many"
    ) %>%
    group_by(
      dataset_version, thread_id, text_scope, lexicon, sentiment
    ) %>%
    summarise(matched_tokens = sum(term_count), .groups = "drop") %>%
    right_join(
      stage_documents %>% crossing(sentiment_levels),
      by = c(
        "dataset_version", "thread_id", "text_scope",
        "lexicon", "sentiment"
      )
    ) %>%
    left_join(
      stage_totals,
      by = c("dataset_version", "thread_id", "text_scope")
    ) %>%
    mutate(
      matched_tokens = replace_na(matched_tokens, 0L),
      rate = 1000 * matched_tokens / total_tokens
    )

  stage_tfidf <- stage_word_counts %>%
    group_by(dataset_version, text_scope) %>%
    group_modify(
      ~ bind_tf_idf(.x, term = word, document = thread_id, n = term_count)
    ) %>%
    ungroup()

  stage_tfidf_totals <- stage_tfidf %>%
    group_by(dataset_version, thread_id, text_scope) %>%
    summarise(total_tfidf = sum(tf_idf), .groups = "drop")

  stage_weighted <- stage_tfidf %>%
    inner_join(
      sentiment_lexicons,
      by = "word",
      relationship = "many-to-many"
    ) %>%
    group_by(
      dataset_version, thread_id, text_scope, lexicon, sentiment
    ) %>%
    summarise(sentiment_tfidf = sum(tf_idf), .groups = "drop") %>%
    right_join(
      stage_documents %>% crossing(sentiment_levels),
      by = c(
        "dataset_version", "thread_id", "text_scope",
        "lexicon", "sentiment"
      )
    ) %>%
    left_join(
      stage_tfidf_totals,
      by = c("dataset_version", "thread_id", "text_scope")
    ) %>%
    mutate(
      sentiment_tfidf = replace_na(sentiment_tfidf, 0),
      tfidf_share = sentiment_tfidf / total_tfidf
    )

  nrc_unweighted <- stage_unweighted %>%
    filter(lexicon == "NRC", sentiment %in% nrc_emotions) %>%
    group_by(dataset_version, text_scope, sentiment) %>%
    summarise(value = mean(rate), .groups = "drop") %>%
    mutate(lexicon = "NRC", metric = "mean_rate_per_1000")

  nrc_weighted <- stage_weighted %>%
    filter(lexicon == "NRC", sentiment %in% nrc_emotions) %>%
    group_by(dataset_version, text_scope, sentiment) %>%
    summarise(value = mean(tfidf_share, na.rm = TRUE), .groups = "drop") %>%
    mutate(lexicon = "NRC", metric = "mean_tfidf_share")

  bing_unweighted <- stage_unweighted %>%
    filter(lexicon == "Bing") %>%
    select(dataset_version, thread_id, text_scope, sentiment, rate) %>%
    pivot_wider(names_from = sentiment, values_from = rate, values_fill = 0) %>%
    mutate(value = positive - negative) %>%
    group_by(dataset_version, text_scope) %>%
    summarise(value = mean(value), .groups = "drop") %>%
    mutate(
      lexicon = "Bing", sentiment = "net",
      metric = "mean_net_rate_per_1000"
    )

  bing_weighted <- stage_weighted %>%
    filter(lexicon == "Bing") %>%
    select(
      dataset_version, thread_id, text_scope,
      sentiment, tfidf_share
    ) %>%
    pivot_wider(
      names_from = sentiment,
      values_from = tfidf_share,
      values_fill = 0
    ) %>%
    mutate(value = positive - negative) %>%
    group_by(dataset_version, text_scope) %>%
    summarise(value = mean(value, na.rm = TRUE), .groups = "drop") %>%
    mutate(
      lexicon = "Bing", sentiment = "net",
      metric = "mean_net_tfidf_share"
    )

  bind_rows(
    nrc_unweighted, nrc_weighted,
    bing_unweighted, bing_weighted
  ) %>%
    mutate(corpus_stage = corpus_stage_name, .before = 1) %>%
    select(
      corpus_stage, dataset_version, text_scope,
      lexicon, sentiment, metric, value
    )
}

sentiment_bot_comparison <- bind_rows(
  summarize_sentiment_stage(
    tokens_raw$variants,
    "before_automated_removal"
  ),
  summarize_sentiment_stage(
    tokens_clean$variants,
    "after_automated_removal"
  )
)

sentiment_bot_robustness <- sentiment_bot_comparison %>%
  pivot_wider(
    names_from = corpus_stage,
    values_from = value
  ) %>%
  mutate(
    absolute_change =
      after_automated_removal - before_automated_removal,
    percent_change = if_else(
      before_automated_removal != 0,
      100 * absolute_change / abs(before_automated_removal),
      NA_real_
    )
  ) %>%
  arrange(dataset_version, text_scope, lexicon, metric, sentiment)

write_csv(
  unweighted_results,
  file.path(output_dir, "sentiment_unweighted_by_thread_no_bots.csv")
)
write_csv(
  weighted_results,
  file.path(output_dir, "sentiment_tfidf_by_thread_no_bots.csv")
)
write_csv(
  nrc_unweighted_summary,
  file.path(output_dir, "nrc_unweighted_summary_no_bots.csv")
)
write_csv(
  nrc_weighted_summary,
  file.path(output_dir, "nrc_tfidf_summary_no_bots.csv")
)
write_csv(
  bing_unweighted_summary,
  file.path(output_dir, "bing_unweighted_summary_no_bots.csv")
)
write_csv(
  bing_weighted_summary,
  file.path(output_dir, "bing_tfidf_summary_no_bots.csv")
)
write_csv(
  sentiment_drivers,
  file.path(output_dir, "sentiment_driver_words.csv")
)
write_csv(
  denominator_sensitivity,
  file.path(output_dir, "sentiment_denominator_sensitivity.csv")
)
write_csv(
  sentiment_bot_robustness,
  file.path(output_dir, "sentiment_bot_removal_robustness.csv")
)

p_nrc <- nrc_unweighted_summary %>%
  filter(dataset_version == "standard_plus_definite") %>%
  ggplot(aes(x = mean_thread_rate, y = reorder(sentiment, mean_thread_rate))) +
  geom_col(fill = "#3B6E8F") +
  facet_wrap(~ text_scope, scales = "free_x") +
  labs(
    title = "NRC emotion-word rates after automated-text removal",
    x = "Mean matched words per 1,000 retained tokens",
    y = NULL
  ) +
  theme_minimal(base_size = 10)

ggsave(
  file.path(figure_dir, "nrc_unweighted_no_bots.png"),
  p_nrc,
  width = 10,
  height = 5.5,
  dpi = 200,
  bg = "white"
)

p_bing <- bing_unweighted_summary %>%
  filter(dataset_version == "standard_plus_definite") %>%
  select(text_scope, mean_positive_rate, mean_negative_rate) %>%
  pivot_longer(
    starts_with("mean_"),
    names_to = "sentiment",
    values_to = "mean_rate"
  ) %>%
  mutate(sentiment = str_remove_all(sentiment, "mean_|_rate")) %>%
  ggplot(aes(x = mean_rate, y = text_scope, fill = sentiment)) +
  geom_col(position = "dodge") +
  scale_fill_manual(values = c(negative = "#B85450", positive = "#4F7F5B")) +
  labs(
    title = "Bing sentiment-word rates after automated-text removal",
    x = "Mean matched words per 1,000 retained tokens",
    y = NULL,
    fill = NULL
  ) +
  theme_minimal(base_size = 11)

ggsave(
  file.path(figure_dir, "bing_unweighted_no_bots.png"),
  p_bing,
  width = 8,
  height = 4.5,
  dpi = 200,
  bg = "white"
)

# -----------------------------------------------------------------------------
# Step 6: retain thread-level cases and create contextual validation evidence.
# -----------------------------------------------------------------------------

top_driver_words <- sentiment_drivers %>%
  filter(
    dataset_version == "standard_plus_definite",
    text_scope == "all_comments"
  ) %>%
  group_by(lexicon, sentiment) %>%
  slice_head(n = 5) %>%
  ungroup() %>%
  distinct(word)

driver_anchors <- tokens_clean$all %>%
  filter(utterance_type != "original_post") %>%
  inner_join(top_driver_words, by = "word") %>%
  transmute(
    anchor_id = row_number(),
    thread_id, utterance_id, utterance_type,
    driver_word = word,
    anchor_position = token_position
  )

driver_context <- driver_anchors %>%
  inner_join(
    tokens_clean$all %>%
      select(thread_id, utterance_id, token_position, word),
    by = c("thread_id", "utterance_id"),
    relationship = "many-to-many"
  ) %>%
  filter(abs(token_position - anchor_position) <= 5) %>%
  mutate(
    display_word = if_else(
      token_position == anchor_position,
      str_c("[ ", word, " ]"),
      word
    )
  ) %>%
  arrange(anchor_id, token_position) %>%
  group_by(
    anchor_id, thread_id, utterance_id,
    utterance_type, driver_word
  ) %>%
  summarise(kwic = str_c(display_word, collapse = " "), .groups = "drop") %>%
  group_by(driver_word) %>%
  slice_head(n = 3) %>%
  ungroup() %>%
  arrange(driver_word, thread_id)

write_csv(
  driver_context,
  file.path(output_dir, "sentiment_driver_kwic_examples.csv")
)

thread_case_summary <- clean_utterances %>%
  group_by(thread_id, sample_group, title) %>%
  summarise(
    original_posts = sum(utterance_type == "original_post"),
    available_top_level = sum(
      utterance_type == "top_level_comment" & !is_removed
    ),
    available_nested = sum(
      utterance_type == "nested_reply" & !is_removed
    ),
    speakers = n_distinct(speaker_id[!is_removed]),
    .groups = "drop"
  )

write_csv(
  thread_case_summary,
  file.path(output_dir, "thread_case_summary_no_bots.csv")
)

# Reply-link audit required before the three approved similarity specifications.
parent_lookup <- utterances_audited %>%
  transmute(
    parent_utterance_id = utterance_id,
    parent_thread_id = thread_id,
    parent_utterance_type = utterance_type,
    parent_is_removed = is_removed,
    parent_automated_category = automated_category,
    parent_text = text
  )

reply_link_records <- clean_utterances %>%
  filter(utterance_type != "original_post", !is_removed) %>%
  select(
    thread_id, utterance_id, utterance_type,
    reply_to, text
  ) %>%
  left_join(
    parent_lookup,
    by = c("reply_to" = "parent_utterance_id")
  ) %>%
  mutate(
    parent_found = !is.na(parent_thread_id),
    same_thread = parent_found & thread_id == parent_thread_id,
    parent_available = parent_found & !parent_is_removed,
    parent_human = parent_available & is.na(parent_automated_category),
    eligible_parent_similarity =
      utterance_type == "nested_reply" &
      parent_found & same_thread & parent_human
  )

reply_link_summary <- reply_link_records %>%
  group_by(utterance_type) %>%
  summarise(
    available_human_comments = n(),
    parent_found = sum(parent_found),
    same_thread_parent = sum(same_thread),
    parent_available = sum(parent_available),
    parent_human = sum(parent_human),
    eligible_parent_similarity = sum(eligible_parent_similarity),
    .groups = "drop"
  )

write_csv(
  reply_link_summary,
  file.path(output_dir, "reply_link_audit_summary.csv")
)
write_csv(
  reply_link_records %>%
    filter(!parent_found | !same_thread | !parent_available | !parent_human),
  file.path(output_dir, "reply_link_ineligible_records.csv")
)

# Compact completion receipt used by the progress log and Checkpoint B.
completion_receipt <- tibble(
  item = c(
    "threads", "comment_records", "available_comments",
    "removed_or_deleted", "confirmed_automated_removed",
    "available_human_comments", "tfidf_variants_identical_threads",
    "eligible_nested_parent_pairs"
  ),
  value = c(
    sample_audit$threads,
    sample_audit$comment_records,
    sample_audit$available_comments,
    sample_audit$removed_or_deleted_comments,
    nrow(automated_audit),
    sum(
      clean_utterances$utterance_type != "original_post" &
        !clean_utterances$is_removed
    ),
    sum(tfidf_variant_check$identical_top10),
    reply_link_summary %>%
      filter(utterance_type == "nested_reply") %>%
      pull(eligible_parent_similarity)
  )
)

write_csv(
  completion_receipt,
  file.path(output_dir, "dataexp_revis_completion_receipt.csv")
)

message("Revision completed. Outputs: ", output_dir)
