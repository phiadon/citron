require 'minitest/autorun'
require 'minitest/mock'
require_relative '../lib/citron/prompt_cache'

class HeadCacheTest < Minitest::Test
  FakeGraph = Struct.new(:output,:closed) do
    def run(previous:,lifetime:,**)
      raise 'wrong trunk' unless previous == [:trunk,42]
      lifetime.defer { closed << output }
      yield output, :arena, 'test'
    end
  end

  def setup
    @closed = []
    @owner = Citron::Compute::Lifetime.new
    @base = [512,1,0.0,1.0]
    active = [[FakeGraph.new(42),:trunk,nil],[nil,:original,nil]]
    @v = Citron::Qwen4Verifier.new(active,nil,131072,1,'test',512)
    @v.instance_variable_set(:@tokens,[42,1,17])
    @v.retain_heads(@base,@owner)
  end

  def change(n)
    key = [512,n,1.5,1.0]
    @v.switch_head(key,nil,false,Citron::Sampling.new(presence_penalty:1.5))
    assert_equal [:trunk,n], @v.instance_variable_get(:@chain)
    assert_equal [42,1,17], @v.instance_variable_get(:@penalty_history)
  end

  def test_lru_and_cleanup
    factory = ->(*args,**opts) { FakeGraph.new(opts.fetch(:candidates),@closed) }
    Citron::Qwen4VerifierGraph.stub(:new,factory) do
      [20,30,20,40].each { |n| change(n) }
      assert_equal [30], @closed
      @v.switch_head(@base,nil,false,Citron::Sampling.new(presence_penalty:0))
      assert_nil @v.instance_variable_get(:@penalty_history)
      assert_equal [:trunk,:original], @v.instance_variable_get(:@chain)
    end
    @owner.close
    assert_equal [30,20,40], @closed
  end

  def test_reject_mid_verification
    @v.instance_variable_set(:@pending,true)
    assert_raises(RuntimeError) { change(20) }
  end
end

class DraftCostTest < Minitest::Test
  def test_only_timing_is_shared_across_requests
    costs = Array.new(8) { [0,0.0] }
    policy = Citron::DFlash2::AdaptiveWindow.new(costs)
    8.times do
      policy.choose([],0.35)
      policy.observe(0,0.010)
      policy.choose([1.0],0.35)
      policy.observe(1,0.015)
    end
    fresh = Citron::DFlash2::AdaptiveWindow.new(costs)
    assert_in_delta 1.5,fresh.instance_variable_get(:@relative)[1],0.001
    assert_equal 0,fresh.instance_variable_get(:@rounds)
    assert_equal 0,fresh.instance_variable_get(:@hits).sum
    fresh.choose([],0.35)
    fresh.observe(0,10.0)
    assert_operator costs.first.last,:<,0.012
  end
end
