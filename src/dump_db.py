import os
from dotenv import load_dotenv
from neo4j import GraphDatabase

load_dotenv("../.env")
uri = os.getenv("NEO4J_URI", "bolt://localhost:7689")
driver = GraphDatabase.driver(uri, auth=(os.getenv("NEO4J_USER", "neo4j"), os.getenv("NEO4J_PASSWORD", "")))

lines = []
with driver.session() as session:
    lines.append("=== LABELS & COUNTS ===")
    for r in session.run("MATCH (n) UNWIND labels(n) AS lbl RETURN lbl, count(*) AS cnt ORDER BY lbl"):
        lines.append(f"  {r['lbl']}: {r['cnt']}")

    lines.append("\n=== RELATIONSHIP TYPES & COUNTS ===")
    for r in session.run("MATCH ()-[rel]->() RETURN type(rel) AS rel, count(*) AS cnt ORDER BY rel"):
        lines.append(f"  {r['rel']}: {r['cnt']}")

    lines.append("\n=== GRAPH SCHEMA PATTERNS (LABEL)-[REL]->(LABEL) ===")
    for r in session.run("MATCH (a)-[rel]->(b) RETURN DISTINCT labels(a) AS src, type(rel) AS rel, labels(b) AS dst ORDER BY rel"):
        lines.append(f"  {r['src']} -[:{r['rel']}]-> {r['dst']}")

    lines.append("\n=== INTENTS ===")
    for r in session.run("MATCH (i:UserIntent) RETURN properties(i) AS p ORDER BY p.id"):
        lines.append(f"  {r['p']}")

    lines.append("\n=== ASSET CLASSES ===")
    for r in session.run("MATCH (c:AssetClass) RETURN properties(c) AS p ORDER BY p.id"):
        lines.append(f"  {r['p']}")

    lines.append("\n=== SECURITY POLICIES & LINKS ===")
    for r in session.run("""
        MATCH (p:SecurityPolicy)
        OPTIONAL MATCH (p)-[:HAS_VERDICT]->(v:Verdict)
        OPTIONAL MATCH (p)-[:BASED_ON]->(lp:LegalProvision)
        OPTIONAL MATCH (p)-[:RESTRICTS]->(i:UserIntent)
        OPTIONAL MATCH (p)-[:TARGETS_ECONOMIC_TYPE]->(et:EconomicType)
        OPTIONAL MATCH (p)-[:TARGETS_LEGAL_FORM]->(lf:LegalForm)
        OPTIONAL MATCH (p)-[:TARGETS_MARKET]->(mk:Market)
        RETURN p.id AS pid, p.priority AS prio, v.id AS verdict, lp.ref AS law,
               collect(DISTINCT i.id) AS intents,
               collect(DISTINCT et.id) AS ets,
               collect(DISTINCT lf.id) AS lfs,
               collect(DISTINCT mk.id) AS mks,
               p.description AS descr
        ORDER BY pid
    """):
        lines.append(f"  {dict(r)}")

    lines.append("\n=== ASSETS & LINKS ===")
    for r in session.run("""
        MATCH (a:Asset)
        OPTIONAL MATCH (a)-[rel]->(t)
        RETURN a.id AS aid, a.name AS name, a.ticker AS ticker,
               collect(DISTINCT {rel: type(rel), dst_labels: labels(t), dst_id: coalesce(t.id, t.name)}) AS out_rels
        ORDER BY aid
    """):
        lines.append(f"  {dict(r)}")

driver.close()
with open("../db_dump.txt", "w", encoding="utf-8") as f:
    f.write("\n".join(lines) + "\n")
print(f"Готово: записано {len(lines)} строк в db_dump.txt")
