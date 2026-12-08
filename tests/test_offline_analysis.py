import unittest

from app.offline_analysis import analyze_offline


class OfflineAnalysisTests(unittest.TestCase):
    def test_prize_payment_example_produces_evidence_based_report(self):
        message = "YOU WON PRICE POOL 3000 TO GET 2000 YOU HAVE TO PAY"

        report = analyze_offline(message)

        self.assertEqual(report.investigation_mode, "offline_demo")
        self.assertEqual(report.status, "completed")
        self.assertEqual(report.category, "lottery_prize")
        self.assertEqual(report.risk_score, 50)
        self.assertEqual(report.risk_level, "Medium")
        evidence = {
            item.evidence_quote
            for item in report.suspicious_indicators
            if item.evidence_quote
        }
        self.assertIn("YOU WON PRICE POOL 3000", evidence)
        self.assertIn("YOU HAVE TO PAY", evidence)
        contributions = {
            item.rule: item for item in report.risk_contributions
        }
        self.assertEqual(contributions["Lottery or prize claim"].points, 20)
        self.assertEqual(contributions["Advance payment request"].points, 30)
        self.assertIn(
            "YOU WON PRICE POOL 3000",
            contributions["Lottery or prize claim"].evidence_quotes,
        )
        self.assertIn(
            "YOU HAVE TO PAY",
            contributions["Advance payment request"].evidence_quotes,
        )
        self.assertIn("Potential financial deception", {
            item.indicator for item in report.suspicious_indicators
        })
        self.assertEqual(report.knowledge_citations, [])
        self.assertIn("provisional", report.assessment)

    def test_registration_job_and_earnings_rules_are_weighted_once(self):
        message = (
            "Work from home job. Earn Rs. 5000 per day. "
            "Pay Rs. 2000 registration fees immediately."
        )

        report = analyze_offline(message)

        names = [item.indicator for item in report.suspicious_indicators]
        self.assertEqual(report.category, "job_offer")
        self.assertIn("Unrealistic job earnings", names)
        self.assertIn("Upfront registration or processing fee", names)
        self.assertIn("Advance payment request", names)
        self.assertIn("Suspicious urgency", names)
        self.assertEqual(report.risk_score, 85)
        earnings = next(
            item.evidence_quote
            for item in report.suspicious_indicators
            if item.indicator == "Unrealistic job earnings"
        )
        self.assertEqual(earnings, "Earn Rs. 5000 per day.")
        contributions = {item.rule: item.points for item in report.risk_contributions}
        self.assertEqual(contributions["Suspicious urgency"], 10)
        self.assertEqual(sum(contributions.values()), report.risk_score)

    def test_http_is_reported_as_transport_warning_not_suspicious_risk(self):
        report = analyze_offline("Visit http://example.invalid for details.")

        self.assertEqual(report.risk_score, 0)
        self.assertEqual(report.risk_level, "Low")
        self.assertEqual(report.risk_contributions, [])
        self.assertEqual(report.url_indicators, [])
        self.assertEqual(len(report.url_transport_warnings), 1)
        self.assertIn("not proof of a scam", report.url_transport_warnings[0].explanation)

    def test_offline_report_has_no_ai_or_rag_execution_claims(self):
        report = analyze_offline("This is a neutral message.")
        names = {item.agent_name for item in report.executed_agents}

        self.assertNotIn("message_analysis", names)
        self.assertNotIn("rag_knowledge", names)
        self.assertNotIn("risk_assessment", names)
        self.assertNotIn("report_generation", names)
        self.assertIn("offline_rule_analysis", names)
        self.assertIn("report_assembly", names)


if __name__ == "__main__":
    unittest.main()
