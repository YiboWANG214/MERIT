import json

def fix_sql_content(instance_id, sql_str):
    """
    Applies specific fixes based on the instance_id to the SQL string.
    """
    if not sql_str:
        return sql_str

    # 1. alien_8: Remove hallucinated text
    if instance_id == "alien_8":
        sql_str = sql_str.replace("either an NTM category or FRT, otherwise 'Others'", "")

    # 2. archeology_5: Fix invalid comment style
    if instance_id == "archeology_5":
        sql_str = sql_str.replace("//*", "/*")

    # 3. archeology_7: Fix trailing comma before FROM
    if instance_id == "archeology_7":
        sql_str = sql_str.replace("scanning_condition_class,\nFROM", "scanning_condition_class\nFROM")
        
    # 4. cross_db_M_5: Fix typo in division / NULLIF logic
    if instance_id == "cross_db_M_5":
        sql_str = sql_str.replace("/ (ac.findtally + 1, 0))", "/ NULLIF(ac.findtally + 1, 0))")

    # 5. crypto_2: Cast to numeric before ROUND
    if instance_id == "crypto_2":
        sql_str = sql_str.replace(
            "ROUND(PERCENTILE_CONT(0.5) WITHIN GROUP (ORDER BY order_fill_rate), 4)",
            "ROUND(PERCENTILE_CONT(0.5) WITHIN GROUP (ORDER BY order_fill_rate)::numeric, 4)"
        )

    # 6. disaster_M_3: Prepend DROP TABLE to avoid "relation already exists"
    if instance_id == "disaster_M_3":
        if "CREATE TABLE archived_coordination" in sql_str and "DROP TABLE" not in sql_str:
            sql_str = sql_str.replace(
                "CREATE TABLE archived_coordination",
                "DROP TABLE IF EXISTS archived_coordination;\nCREATE TABLE archived_coordination"
            )

    # 7. fake_7: Fix trailing comma
    if instance_id == "fake_7":
        sql_str = sql_str.replace("coordscore,\nFROM", "coordscore\nFROM")

    # 8. insider_2: Cast to numeric before ROUND
    if instance_id == "insider_2":
        sql_str = sql_str.replace(
            "ROUND(PERCENTILE_CONT(0.5) WITHIN GROUP (ORDER BY sdlr), 2)",
            "ROUND(PERCENTILE_CONT(0.5) WITHIN GROUP (ORDER BY sdlr)::numeric, 2)"
        )

    # 9. insider_M_3: Prepend DROP FUNCTION to avoid return type conflict
    if instance_id == "insider_M_3":
        if "CREATE OR REPLACE FUNCTION get_trader_omi_distribution" in sql_str and "DROP FUNCTION" not in sql_str:
            sql_str = "DROP FUNCTION IF EXISTS get_trader_omi_distribution(character varying);\n" + sql_str

    # 10. mental_7: Cast CORR result to numeric before ROUND
    if instance_id == "mental_7":
        sql_str = sql_str.replace("ROUND(CORR(tar, psm), 4)", "ROUND(CORR(tar, psm)::numeric, 4)")

    # 11. museum_11: Cast to numeric before ROUND
    if instance_id == "museum_11":
        sql_str = sql_str.replace("ROUND(cbe,2)", "ROUND(cbe::numeric, 2)")

    # 12. museum_4: Cast to numeric before ROUND
    if instance_id == "museum_4":
        sql_str = sql_str.replace("ROUND(cbe,2)", "ROUND(cbe::numeric, 2)")

    # 13. museum_5: Cast AVG result to numeric before ROUND
    if instance_id == "museum_5":
        sql_str = sql_str.replace(
            "ROUND(AVG(mdr) FILTER (WHERE is_accel), 2)",
            "ROUND(AVG(mdr) FILTER (WHERE is_accel)::numeric, 2)"
        )
        sql_str = sql_str.replace(
            "ROUND(AVG(mdr) FILTER (WHERE NOT is_accel), 2)",
            "ROUND(AVG(mdr) FILTER (WHERE NOT is_accel)::numeric, 2)"
        )

    # 14. museum_7: Remove double quotes from table names to fix case sensitivity error
    if instance_id == "museum_7":
        sql_str = sql_str.replace('"EnvironmentalReadingsCore"', 'EnvironmentalReadingsCore')
        sql_str = sql_str.replace('"Showcases"', 'Showcases')
        sql_str = sql_str.replace('"ShowcaseRef"', 'ShowcaseRef')
        sql_str = sql_str.replace('"ShowcaseReg"', 'ShowcaseReg')
        sql_str = sql_str.replace('"TempVar24h"', 'TempVar24h')
        sql_str = sql_str.replace('"HumVar24h"', 'HumVar24h')
        sql_str = sql_str.replace('"LeakRate"', 'LeakRate')
        sql_str = sql_str.replace('"SealCondition"', 'SealCondition')
        sql_str = sql_str.replace('"MaintStatus"', 'MaintStatus')
        sql_str = sql_str.replace('"FilterStatus"', 'FilterStatus')
        sql_str = sql_str.replace('"SilicaGelStatus"', 'SilicaGelStatus')

    # 15. museum_M_4: Prepend DROP CONSTRAINT to avoid "already exists"
    if instance_id == "museum_M_4":
        if "ADD CONSTRAINT hist_sign_rating_check" in sql_str and "DROP CONSTRAINT" not in sql_str:
            sql_str = sql_str.replace(
                "ALTER TABLE ArtifactRatings\nADD CONSTRAINT",
                "ALTER TABLE ArtifactRatings DROP CONSTRAINT IF EXISTS hist_sign_rating_check;\nALTER TABLE ArtifactRatings\nADD CONSTRAINT"
            )

    # 16. news_4: Cast PERCENT_RANK to numeric before ROUND
    if instance_id == "news_4":
        sql_str = sql_str.replace(
            "ROUND(PERCENT_RANK() OVER (ORDER BY avg_subscription_value DESC), 4)",
            "ROUND(PERCENT_RANK() OVER (ORDER BY avg_subscription_value DESC)::numeric, 4)"
        )

    # 17. news_M_3: Prepend DROP TRIGGER to avoid "already exists"
    if instance_id == "news_M_3":
        if "CREATE TRIGGER trg_after_insert_interactions" in sql_str and "DROP TRIGGER" not in sql_str:
            sql_str = "DROP TRIGGER IF EXISTS trg_after_insert_interactions ON interactions;\n" + sql_str

    # 18. news_M_4: Prepend DROP INDEX to avoid "already exists"
    if instance_id == "news_M_4":
        if "CREATE INDEX idx_users_user_preferences_interests" in sql_str and "DROP INDEX" not in sql_str:
            sql_str = "DROP INDEX IF EXISTS idx_users_user_preferences_interests;\n" + sql_str

    # 19. virtual_2: Cast string literal to DATE
    if instance_id == "virtual_2":
        sql_str = sql_str.replace(
            "i.timemark > '2025-04-30' - INTERVAL",
            "i.timemark > DATE '2025-04-30' - INTERVAL"
        )

    return sql_str

def process_file(input_path, output_path):
    fixed_count = 0
    with open(input_path, 'r', encoding='utf-8') as infile, \
         open(output_path, 'w', encoding='utf-8') as outfile:
        
        for line in infile:
            if not line.strip():
                continue
                
            data = json.loads(line)
            instance_id = data.get('instance_id')
            
            # Fix Base SQL
            if 'sol_sql' in data:
                original = data['sol_sql']
                if isinstance(original, list):
                    data['sol_sql'] = [fix_sql_content(instance_id, s) for s in original]
                else:
                    data['sol_sql'] = fix_sql_content(instance_id, original)
            
            # Fix Follow-up SQL
            if 'follow_up' in data and 'sol_sql' in data['follow_up']:
                original_fu = data['follow_up']['sol_sql']
                if isinstance(original_fu, list):
                    data['follow_up']['sol_sql'] = [fix_sql_content(instance_id, s) for s in original_fu]
                else:
                    data['follow_up']['sol_sql'] = fix_sql_content(instance_id, original_fu)

            outfile.write(json.dumps(data, ensure_ascii=False) + '\n')
            fixed_count += 1
            
    print(f"Processed {fixed_count} lines. Fixed file saved to {output_path}")

if __name__ == "__main__":
    # Change these paths to your actual file locations
    INPUT_FILE = "data/bird-interact-lite/bird_interact_data_before_fix.jsonl"
    OUTPUT_FILE = "data/bird-interact-lite/bird_interact_data.jsonl"
    
    process_file(INPUT_FILE, OUTPUT_FILE)