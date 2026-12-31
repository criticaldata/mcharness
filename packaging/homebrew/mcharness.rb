class Mcharness < Formula
  include Language::Python::Virtualenv

  desc "Zero-dependency five-wall isolation and provenance harness for LLM evaluation"
  homepage "https://criticaldata.github.io/mcharness/"
  url "https://files.pythonhosted.org/packages/2b/55/de2760a8bb0118cc7d6206a69a7b952eb6ce37d0d533f1560c816a506267/mcharness-0.1.0.tar.gz"
  sha256 "765835a427b71f77a7f405f9100b3fae559dd034d5add7280abee115beabe5e9"
  license "MIT"

  depends_on "python-setuptools" => :build
  depends_on "python@3.12"

  def install
    virtualenv_install_with_resources
  end

  test do
    assert_match "mcharness #{version}", shell_output("#{bin}/mcharness version")
    assert_match "subprocess", shell_output("#{bin}/mcharness list-backends")
    assert_match '"passed": true', shell_output("#{bin}/mcharness verify-isolation --backend subprocess")
  end
end
